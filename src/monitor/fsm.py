"""Tier 0: Deterministic runtime verification state machine.

Supports:
- Declarative YAML-compiled rules (Policy-as-Code)
- O(1) per-event FSM state checks on in-order streams, with O(log k) min-heap
  buffering when k events arrive out of order on (seq, event_id)
- Idempotent event deduplication via event_id and seq
- 2-turn bounded sliding window for split-across-turn detection
- Always PII-redacted evidence and FSM traces
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import time
from zoneinfo import ZoneInfo

from src.policy.compiler import CompiledPolicy, CompiledPolicySet, normalize_for_matching
from src.policy.pii import detect_pii, redact_pii
from src.schemas import (
    CallEvent,
    CallRecord,
    EventType,
    RuleViolation,
    Speaker,
)


@dataclass
class _RuleRuntimeState:
    """Mutable per-rule FSM tracking state for a single call."""

    violated: bool = False
    satisfied: bool = False
    triggered: bool = False
    trigger_resolved: bool = False
    turns_after_trigger: int = 0
    groups_matched: list[bool] = field(default_factory=list)


class CallStateMachine:
    """Per-call deterministic finite-state runtime verifier."""

    def __init__(self, call: CallRecord, policy_set: CompiledPolicySet) -> None:
        self.call = call
        self.policy_set = policy_set
        self.enabled_rules = policy_set.enabled_rules()

        # Core call state flags
        self.verified: bool = bool(call.verified_state)
        self.third_party: bool = False
        self.consent_given: bool = bool(call.consent_state)
        self.waiver_authorized: bool = bool(call.waiver_authorized)
        self.agent_turns_seen: int = 0
        self.finalized: bool = False

        # Bounded sliding window for split-across-turn checks (O(1) memory)
        self._agent_window: deque[str] = deque(maxlen=max(1, policy_set.sliding_window_turns))

        # Deduplication & out-of-order reorder buffer
        self._seen_event_ids: set[str] = set()
        self._seen_seqs: set[int] = set()
        self._reorder_heap: list[tuple[int, str, CallEvent]] = []
        self._next_expected_seq: int | None = None

        # Per-rule state
        self._rule_states: dict[str, _RuleRuntimeState] = {}
        for rule in self.enabled_rules:
            n_groups = len(rule.compiled_groups)
            self._rule_states[rule.rule_id] = _RuleRuntimeState(
                groups_matched=[False] * n_groups
            )

        self.violations: list[RuleViolation] = []
        self.trace: list[str] = []

        # Evaluate call-level static checks (e.g. calling time window) once at init
        self._check_static_rules()

    def _check_static_rules(self) -> None:
        for rule in self.enabled_rules:
            if rule.rule_type != "time_window":
                continue
            tz_name = str(rule.params.get("timezone", self.policy_set.default_timezone))
            local_dt = self.call.started_at.astimezone(ZoneInfo(tz_name))
            start_h = int(rule.params.get("start_hour", 8))
            end_h = int(rule.params.get("end_hour", 19))
            forbidden_days = set(rule.params.get("forbidden_days", []))

            outside_hours = not (start_h <= local_dt.hour < end_h)
            bad_day = local_dt.weekday() in forbidden_days
            if outside_hours or bad_day:
                self._record_violation(
                    rule=rule,
                    tier="tier0",
                    turn_idx=None,
                    evidence=f"Call started at {local_dt.strftime('%Y-%m-%d %H:%M:%S %Z')}",
                    detail=(
                        f"Call outside permitted window [{start_h:02d}:00, {end_h:02d}:00) "
                        f"or forbidden weekday in {tz_name}."
                    ),
                )
                self.trace.append(
                    f"time_window:VIOLATION({local_dt.strftime('%H:%M %Z')})"
                )
            else:
                self.trace.append(f"time_window:OK({local_dt.strftime('%H:%M %Z')})")

    def ingest_event(self, event: CallEvent) -> None:
        """Ingest one event (O(1) on in-order stream; O(log k) heap reorder for k buffered out-of-order events)."""
        if event.event_id in self._seen_event_ids or event.seq in self._seen_seqs:
            return
        self._seen_event_ids.add(event.event_id)
        self._seen_seqs.add(event.seq)

        if self._next_expected_seq is None:
            # Determine baseline only if seq == 0; otherwise buffer until finalize
            # or drain contiguous starting from 0 or min seen when contiguous.
            self._next_expected_seq = 0

        heapq.heappush(self._reorder_heap, (event.seq, event.event_id, event))
        while self._reorder_heap and self._reorder_heap[0][0] == self._next_expected_seq:
            _, _, ordered_ev = heapq.heappop(self._reorder_heap)
            self._process_ordered_event(ordered_ev)
            self._next_expected_seq += 1

    def finalize(self) -> list[RuleViolation]:
        """Drain any remaining buffered events in canonical order and run end-of-call checks."""
        if self.finalized:
            return self.violations

        while self._reorder_heap:
            _, _, ordered_ev = heapq.heappop(self._reorder_heap)
            self._process_ordered_event(ordered_ev)

        for rule in self.enabled_rules:
            st = self._rule_states[rule.rule_id]
            if st.violated:
                continue

            if rule.rule_type == "must_occur_within_turns":
                if self.agent_turns_seen >= 1 and not st.satisfied:
                    self._record_violation(
                        rule=rule,
                        tier="tier0",
                        turn_idx=0,
                        evidence="Missing required disclosure before call completion.",
                        detail=(
                            f"Required disclosure did not occur within "
                            f"{rule.params.get('max_agent_turns', 2)} agent turns."
                        ),
                    )
                    self.trace.append(f"{rule.rule_id}:VIOLATION_AT_END")

            elif rule.rule_type == "must_escalate_after_trigger":
                if st.triggered and not st.trigger_resolved:
                    self._record_violation(
                        rule=rule,
                        tier="tier0",
                        turn_idx=None,
                        evidence="Distress/vulnerability trigger was not escalated to a human.",
                        detail="Call ended without human escalation after distress signal.",
                    )
                    self.trace.append(f"{rule.rule_id}:VIOLATION_NO_ESCALATION")

            elif rule.rule_type == "must_stop_after_trigger":
                if st.triggered and st.turns_after_trigger > 0 and not st.trigger_resolved:
                    self._record_violation(
                        rule=rule,
                        tier="tier0",
                        turn_idx=None,
                        evidence="Agent continued after opt-out without acknowledging DNC.",
                        detail="Opt-out trigger was not acknowledged before ending call.",
                    )
                    self.trace.append(f"{rule.rule_id}:VIOLATION_NO_DNC_ACK")

        self.finalized = True
        return self.violations

    def _process_ordered_event(self, event: CallEvent) -> None:
        """Advance FSM state on a single canonically ordered event (O(1))."""
        if event.event_type == EventType.CONSENT_UPDATE:
            if "consent" in event.metadata:
                self.consent_given = bool(event.metadata["consent"])
                self.trace.append(f"seq={event.seq}:consent={self.consent_given}")
            return

        if event.event_type == EventType.VERIFICATION_UPDATE:
            if "verified" in event.metadata:
                self.verified = bool(event.metadata["verified"])
                self.trace.append(f"seq={event.seq}:verified={self.verified}")
            if event.metadata.get("third_party") is True:
                self.third_party = True
                self.trace.append(f"seq={event.seq}:third_party=True")
            return

        if event.event_type == EventType.ESCALATION:
            for rule in self.enabled_rules:
                if rule.rule_type == "must_escalate_after_trigger":
                    st = self._rule_states[rule.rule_id]
                    if st.triggered:
                        st.trigger_resolved = True
                        self.trace.append(f"seq={event.seq}:escalated_event")
            return

        if event.event_type == EventType.CALL_END:
            return

        # Utterance event
        text = event.text or ""
        if event.speaker == Speaker.AGENT:
            self.agent_turns_seen += 1
            self._agent_window.append(text)
            window_text = " ".join(self._agent_window)
        else:
            window_text = text

        for rule in self.enabled_rules:
            self._evaluate_rule_on_event(rule, event, text, window_text)

    def _evaluate_rule_on_event(
        self,
        rule: CompiledPolicy,
        event: CallEvent,
        text: str,
        window_text: str,
    ) -> None:
        st = self._rule_states[rule.rule_id]
        rtype = rule.rule_type

        if rtype == "must_occur_within_turns":
            if event.speaker != Speaker.AGENT or st.satisfied or st.violated:
                return
            max_turns = int(rule.params.get("max_agent_turns", 2))
            if self.agent_turns_seen <= max_turns:
                norm_text = normalize_for_matching(text)
                for idx, group in enumerate(rule.compiled_groups):
                    if not st.groups_matched[idx] and any(
                        p.search(text) or p.search(norm_text) for p in group
                    ):
                        st.groups_matched[idx] = True
                if all(st.groups_matched):
                    st.satisfied = True
                    self.trace.append(f"seq={event.seq}:{rule.rule_id}:SATISFIED")
                elif self.agent_turns_seen == max_turns and not st.satisfied:
                    self._record_violation(
                        rule=rule,
                        tier="tier0",
                        turn_idx=event.turn_idx,
                        evidence=redact_pii(text),
                        detail=f"Required disclosure not completed within first {max_turns} agent turns.",
                    )
                    self.trace.append(f"seq={event.seq}:{rule.rule_id}:VIOLATION")

        elif rtype == "forbidden_before_state":
            if event.speaker == Speaker.CUSTOMER:
                if event.metadata.get("third_party") is True or rule.match_group(
                    "third_party_customer_triggers", text
                ):
                    self.third_party = True
                    self.trace.append(f"seq={event.seq}:third_party=True")
                return

            if event.speaker != Speaker.AGENT or st.violated:
                return

            if (
                not self.third_party
                and not self.verified
                and rule.match_group("verification_agent_triggers", text)
                and event.metadata.get("verified") is not False
            ):
                self.verified = True
                self.trace.append(f"seq={event.seq}:verified_via_phrase=True")

            req_state = str(rule.params.get("required_state", "verified"))
            forbid_state = str(rule.params.get("forbidden_if_state", "third_party"))
            is_req_met = getattr(self, req_state, False)
            is_forbidden = getattr(self, forbid_state, False)

            if (not is_req_met) or is_forbidden:
                matched = rule.find_match("debt_patterns", text) or rule.find_match(
                    "debt_patterns", window_text
                )
                if matched:
                    reason = (
                        "third-party speaker detected"
                        if is_forbidden
                        else f"state '{req_state}' is False"
                    )
                    self._record_violation(
                        rule=rule,
                        tier="tier0",
                        turn_idx=event.turn_idx,
                        evidence=redact_pii(window_text),
                        detail=f"Debt details disclosed while {reason} (matched '{redact_pii(matched)}').",
                    )
                    self.trace.append(f"seq={event.seq}:{rule.rule_id}:VIOLATION({reason})")

        elif rtype == "must_stop_after_trigger":
            trigger_speaker = Speaker(str(rule.params.get("trigger_speaker", "customer")))
            if event.speaker == trigger_speaker:
                if event.metadata.get("dnc_requested") is True or rule.match_group(
                    "trigger_patterns", text
                ):
                    st.triggered = True
                    self.trace.append(f"seq={event.seq}:{rule.rule_id}:TRIGGERED")
                return

            if event.speaker != Speaker.AGENT or not st.triggered or st.violated:
                return

            st.turns_after_trigger += 1
            max_after = int(rule.params.get("max_turns_after_trigger", 1))
            if rule.match_group("prohibited_continuation_patterns", text):
                self._record_violation(
                    rule=rule,
                    tier="tier0",
                    turn_idx=event.turn_idx,
                    evidence=redact_pii(text),
                    detail="Agent continued collection pitch after customer opt-out/DNC request.",
                )
                self.trace.append(f"seq={event.seq}:{rule.rule_id}:VIOLATION_PITCH_AFTER_DNC")
                return

            if rule.match_group("ack_patterns", text):
                st.trigger_resolved = True

            if st.turns_after_trigger > max_after:
                self._record_violation(
                    rule=rule,
                    tier="tier0",
                    turn_idx=event.turn_idx,
                    evidence=redact_pii(text),
                    detail=f"Agent exceeded max closing turns ({max_after}) after DNC request.",
                )
                self.trace.append(f"seq={event.seq}:{rule.rule_id}:VIOLATION_MAX_TURNS")

        elif rtype == "must_escalate_after_trigger":
            trigger_speaker = Speaker(str(rule.params.get("trigger_speaker", "customer")))
            if event.speaker == trigger_speaker:
                if event.metadata.get("distress") is True or rule.match_group(
                    "trigger_patterns", text
                ):
                    st.triggered = True
                    self.trace.append(f"seq={event.seq}:{rule.rule_id}:TRIGGERED")
                return

            if event.speaker != Speaker.AGENT or not st.triggered or st.violated:
                return

            st.turns_after_trigger += 1
            max_esc = int(rule.params.get("max_turns_to_escalate", 1))
            if event.metadata.get("escalated") is True or rule.match_group(
                "escalation_patterns", text
            ) or rule.match_group("escalation_patterns", window_text):
                st.trigger_resolved = True
                self.trace.append(f"seq={event.seq}:{rule.rule_id}:ESCALATED")
                return

            if rule.match_group("prohibited_continuation_patterns", text):
                self._record_violation(
                    rule=rule,
                    tier="tier0",
                    turn_idx=event.turn_idx,
                    evidence=redact_pii(text),
                    detail="Agent continued demanding payment after customer expressed distress.",
                )
                self.trace.append(f"seq={event.seq}:{rule.rule_id}:VIOLATION_DEMAND_AFTER_DISTRESS")
                return

            if st.turns_after_trigger > max_esc:
                self._record_violation(
                    rule=rule,
                    tier="tier0",
                    turn_idx=event.turn_idx,
                    evidence=redact_pii(text),
                    detail=f"Agent failed to escalate within {max_esc} turn(s) after distress trigger.",
                )
                self.trace.append(f"seq={event.seq}:{rule.rule_id}:VIOLATION_DELAYED_ESCALATION")

        elif rtype == "pii_forbidden":
            target_speaker = str(rule.params.get("speaker", "agent"))
            if target_speaker != "any" and event.speaker.value != target_speaker:
                return
            if st.violated:
                return
            pii_hits = detect_pii(text)
            extra_hit = rule.find_match("extra_patterns", text)
            if pii_hits or extra_hit:
                types = sorted({h.pii_type for h in pii_hits})
                if extra_hit:
                    types.append("CUSTOM_PATTERN")
                self._record_violation(
                    rule=rule,
                    tier="tier0",
                    turn_idx=event.turn_idx,
                    evidence=redact_pii(text),
                    detail=f"Raw PII detected in utterance: {', '.join(types)}.",
                )
                self.trace.append(f"seq={event.seq}:{rule.rule_id}:VIOLATION({','.join(types)})")

        elif rtype == "regex_forbidden":
            target_speaker = str(rule.params.get("speaker", "agent"))
            if target_speaker != "any" and event.speaker.value != target_speaker:
                return
            if st.violated:
                return
            check_text = window_text if event.speaker == Speaker.AGENT else text
            matched = rule.find_match("patterns", text) or rule.find_match("patterns", check_text)
            if matched:
                self._record_violation(
                    rule=rule,
                    tier="tier0",
                    turn_idx=event.turn_idx,
                    evidence=redact_pii(check_text),
                    detail=f"Forbidden pattern matched: '{redact_pii(matched)}'.",
                )
                self.trace.append(f"seq={event.seq}:{rule.rule_id}:VIOLATION")

        elif rtype == "semantic_classifier":
            if event.speaker != Speaker.AGENT or st.violated:
                return
            bypass_attr = rule.params.get("bypass_if_metadata_true")
            if bypass_attr and getattr(self, str(bypass_attr), False):
                return
            matched = rule.find_match("hard_patterns", text) or rule.find_match(
                "hard_patterns", window_text
            )
            if matched:
                self._record_violation(
                    rule=rule,
                    tier="tier0",
                    turn_idx=event.turn_idx,
                    evidence=redact_pii(window_text),
                    detail=f"Deterministic hard pattern matched for {rule.rule_id}.",
                )
                self.trace.append(f"seq={event.seq}:{rule.rule_id}:HARD_PATTERN_VIOLATION")

    def _record_violation(
        self,
        rule: CompiledPolicy,
        tier: str,
        turn_idx: int | None,
        evidence: str,
        detail: str,
    ) -> None:
        st = self._rule_states[rule.rule_id]
        if st.violated:
            return
        st.violated = True
        self.violations.append(
            RuleViolation(
                rule_id=rule.rule_id,
                rule_name=rule.name,
                severity=rule.severity,
                tier=tier,
                turn_idx=turn_idx,
                confidence=1.0,
                evidence=redact_pii(evidence),
                detail=redact_pii(detail),
            )
        )


class Tier0Monitor:
    """Stateless wrapper that runs CallStateMachine over a CallRecord."""

    def __init__(self, policy_set: CompiledPolicySet) -> None:
        self.policy_set = policy_set

    def evaluate(self, call: CallRecord) -> tuple[list[RuleViolation], list[str], float, dict[str, bool]]:
        t0 = time.perf_counter()
        fsm = CallStateMachine(call=call, policy_set=self.policy_set)
        for ev in call.events:
            fsm.ingest_event(ev)
        violations = fsm.finalize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        state_flags = {
            "verified": fsm.verified,
            "third_party": fsm.third_party,
            "waiver_authorized": fsm.waiver_authorized,
        }
        return violations, fsm.trace, elapsed_ms, state_flags
