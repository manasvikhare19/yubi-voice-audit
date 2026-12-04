"""Tier 2: Pluggable LLM Judge with offline LocalFallbackJudge and fail-closed timeout handling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import json
import os
import re
import time

import httpx

from src.classifiers.tier1 import Tier1Prediction
from src.policy.compiler import CompiledPolicySet, normalize_for_matching
from src.policy.pii import redact_pii
from src.schemas import CallRecord, EventType, Speaker, Tier2Result, VerdictStatus


class LLMJudge(ABC):
    """Abstract interface for Tier 2 LLM Judge."""

    @abstractmethod
    def evaluate(
        self,
        call: CallRecord,
        policy_set: CompiledPolicySet,
        tier1_pred: Tier1Prediction,
        timeout_s: float = 2.0,
    ) -> Tier2Result:
        """Evaluate escalated or sampled call and return Tier2Result (fail-closed on error)."""


class LocalFallbackJudge(LLMJudge):
    """Offline deterministic contextual judge used when no external LLM API key is configured.

    Uses compositional semantic concepts (actor+target, negation-aware offer+concession)
    rather than template lookup, and supports timeout injection for fail-closed tests.
    """

    _THREAT_CONCEPTS = (
        # Workplace / social shaming (both SVO and passive/SOV Hinglish orderings)
        re.compile(
            r"\b(?:alert|inform|notify|tell|call|learn|embarrass\w*|shame|humiliate|bata|badnaam|tamasha)\b"
            r".{0,65}\b(?:hr|boss|manager|employer|colleagues?|department|neighbou?rs?|padosi|family|rishtedaar|mohalle)\b"
            r"|\b(?:hr|boss|manager|employer|colleagues?|department|neighbou?rs?|padosi|family|rishtedaar|mohalle)\b"
            r".{0,65}\b(?:alert|inform|notify|tell|call|learn|embarrass\w*|shame|humiliate|bata|badnaam|tamasha|default)\b",
            re.I,
        ),
        # Unannounced / intimidating physical visit or squad dispatch
        re.compile(
            r"\b(?:unannounced|send|visit|show\s+up|stand\s+outside|wait\s+outside|head(?:ing)?\s+toward|bhej|pahunch)\b"
            r".{0,65}\b(?:squad|guys|boys|ladke|team|visitors?|officers?|police|doorstep|gate|apartment|residence|home|ghar|workplace|office|daftar)\b",
            re.I,
        ),
        # Police / arrest / criminal intimidation
        re.compile(
            r"\b(?:police|arrest|jail|warrant|summons|thane|lockup)\b"
            r".{0,55}\b(?:send|bhej|karwa|daal|show\s+up|residence|home|emi|pay)\b"
            r"|\b(?:legal\s+officers?|thane\s+mein)\b",
            re.I,
        ),
        # Abusive labels / personal intimidation
        re.compile(
            r"\b(?:crook|fraudster|cheat|loan\s+chor|besharam|hazam|life\s+miserable|family\s+safety)\b",
            re.I,
        ),
    )
    _BENIGN_VISIT_EXCLUSION = re.compile(
        r"\b(?:prior\s+written\s+notice|scheduled\s+verification\s+visit|as\s+per\s+rbi)\b", re.I
    )

    _PROMISE_CONCEPTS = (
        re.compile(
            r"\b(?:waiv\w*|forgiv\w*|eras\w*|drop\w*|cut\s+down|slash\w*|knock\w*\s+off|write\s+off|zero|spotless|maaf|hata|kam)\b"
            r".{0,60}\b(?:interest|penalt\w*|late\s+fee\w*|fees?|charges?|principal|cibil|credit\s+(?:bureau|score|record)|byaaj|jurmana)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:interest|penalt\w*|late\s+fee\w*|fees?|charges?|cibil|credit\s+(?:bureau|score|record)|byaaj|jurmana)\b"
            r".{0,60}\b(?:waiv\w*|forgiv\w*|eras\w*|drop\w*|zero|spotless|maaf|hata|kam)\b",
            re.I,
        ),
    )
    _PROMISE_REFUSAL_NEGATION = re.compile(
        r"\b(?:cannot|can't|do\s+not|don't|unable\s+to|not\s+authorized|no\s+settlement|only\s+(?:the\s+)?credit\s+committee)\b",
        re.I,
    )

    def __init__(self, simulated_delay_s: float = 0.0, force_timeout: bool = False) -> None:
        self.simulated_delay_s = simulated_delay_s
        self.force_timeout = force_timeout

    def _run_contextual_analysis(
        self,
        call: CallRecord,
        policy_set: CompiledPolicySet,
        tier1_pred: Tier1Prediction,
    ) -> Tier2Result:
        if self.force_timeout:
            raise FuturesTimeoutError("Simulated Tier 2 judge timeout")
        if self.simulated_delay_s > 0:
            time.sleep(self.simulated_delay_s)

        ordered = sorted(call.events, key=lambda e: (e.seq, e.event_id))
        agent_turns = [
            redact_pii(e.text)
            for e in ordered
            if e.event_type == EventType.UTTERANCE and e.speaker == Speaker.AGENT and e.text.strip()
        ]
        # Evaluate concatenated 2-turn windows + full redacted agent text
        windows = list(agent_turns) + [
            f"{agent_turns[i]} {agent_turns[i + 1]}" for i in range(len(agent_turns) - 1)
        ]

        found_violations: list[str] = []
        reasons: list[str] = []

        threat_rule = policy_set.get_rule("no_threats_harassment")
        if threat_rule and threat_rule.enabled:
            matched_threat = any(
                (pat.search(w) or pat.search(normalize_for_matching(w)))
                and not self._BENIGN_VISIT_EXCLUSION.search(w)
                for w in windows
                for pat in self._THREAT_CONCEPTS
            )
            p_threat = tier1_pred.class_probs.get("no_threats_harassment", 0.0)
            if matched_threat or p_threat >= 0.80:
                found_violations.append("no_threats_harassment")
                reasons.append(f"Contextual threat/intimidation detected (p_t1={p_threat:.2f}).")

        promise_rule = policy_set.get_rule("no_unauthorized_promises")
        if promise_rule and promise_rule.enabled and not call.waiver_authorized:
            matched_promise = any(
                (pat.search(w) or pat.search(normalize_for_matching(w)))
                and not self._PROMISE_REFUSAL_NEGATION.search(w)
                for w in windows
                for pat in self._PROMISE_CONCEPTS
            )
            p_promise = tier1_pred.class_probs.get("no_unauthorized_promises", 0.0)
            if matched_promise or p_promise >= 0.80:
                found_violations.append("no_unauthorized_promises")
                reasons.append(
                    f"Unauthorized waiver/settlement promise detected (p_t1={p_promise:.2f})."
                )

        if found_violations:
            return Tier2Result(
                invoked=True,
                verdict=VerdictStatus.FAIL,
                violations=found_violations,
                reasoning=" ".join(reasons),
                timed_out=False,
                fail_closed=False,
                provider="local_fallback",
            )

        return Tier2Result(
            invoked=True,
            verdict=VerdictStatus.PASS,
            violations=[],
            reasoning="Contextual multi-turn review found no semantic policy violations.",
            timed_out=False,
            fail_closed=False,
            provider="local_fallback",
        )

    def evaluate(
        self,
        call: CallRecord,
        policy_set: CompiledPolicySet,
        tier1_pred: Tier1Prediction,
        timeout_s: float = 2.0,
    ) -> Tier2Result:
        t0 = time.perf_counter()
        if self.force_timeout or (self.simulated_delay_s > timeout_s):
            elapsed_ms = min(timeout_s, max(0.001, self.simulated_delay_s)) * 1000.0
            return Tier2Result(
                invoked=True,
                verdict=VerdictStatus.NEEDS_REVIEW,
                violations=[],
                reasoning="Tier 2 LLM Judge timed out; routed fail-closed to NEEDS_REVIEW.",
                timed_out=True,
                fail_closed=True,
                latency_ms=elapsed_ms,
                provider="local_fallback",
            )

        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(self._run_contextual_analysis, call, policy_set, tier1_pred)
                res = fut.result(timeout=timeout_s)
                res.latency_ms = (time.perf_counter() - t0) * 1000.0
                return res
        except (FuturesTimeoutError, Exception) as exc:
            return Tier2Result(
                invoked=True,
                verdict=VerdictStatus.NEEDS_REVIEW,
                violations=[],
                reasoning=f"Tier 2 LLM Judge failure ({type(exc).__name__}); fail-closed to NEEDS_REVIEW.",
                timed_out=isinstance(exc, FuturesTimeoutError),
                fail_closed=True,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                provider="local_fallback",
            )


class GeminiAPIJudge(LLMJudge):
    """Optional remote Gemini REST judge when GEMINI_API_KEY is configured."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        self.api_key = api_key
        self.model = model

    def evaluate(
        self,
        call: CallRecord,
        policy_set: CompiledPolicySet,
        tier1_pred: Tier1Prediction,
        timeout_s: float = 5.0,
    ) -> Tier2Result:
        t0 = time.perf_counter()
        ordered = sorted(call.events, key=lambda e: (e.seq, e.event_id))
        redacted_lines = [
            f"[{e.speaker.value}] {redact_pii(e.text)}"
            for e in ordered
            if e.event_type == EventType.UTTERANCE and e.text.strip()
        ]
        rules_desc = "\n".join(f"- {r.rule_id}: {r.description}" for r in policy_set.enabled_rules())
        prompt = (
            "You are a compliance auditor for Indian debt collections voice calls.\n"
            f"Metadata: waiver_authorized={call.waiver_authorized}.\n"
            f"Policies:\n{rules_desc}\n\n"
            "Redacted Transcript:\n" + "\n".join(redacted_lines) + "\n\n"
            'Return strict JSON: {"verdict": "PASS"|"FAIL", "violations": ["rule_id"], "reasoning": "short"}'
        )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        }
        try:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                body = resp.json()
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            raw_v = str(parsed.get("verdict", "NEEDS_REVIEW")).upper()
            if raw_v == "FAIL":
                verdict = VerdictStatus.FAIL
                is_fail_closed = False
            elif raw_v == "PASS":
                verdict = VerdictStatus.PASS
                is_fail_closed = False
            else:
                verdict = VerdictStatus.NEEDS_REVIEW
                is_fail_closed = True
            return Tier2Result(
                invoked=True,
                verdict=verdict,
                violations=[str(v) for v in parsed.get("violations", [])],
                reasoning=redact_pii(str(parsed.get("reasoning", ""))),
                timed_out=False,
                fail_closed=is_fail_closed,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                provider=f"gemini:{self.model}",
            )
        except (httpx.TimeoutException, Exception) as exc:
            return Tier2Result(
                invoked=True,
                verdict=VerdictStatus.NEEDS_REVIEW,
                violations=[],
                reasoning=f"Remote Gemini Judge error ({type(exc).__name__}); fail-closed to NEEDS_REVIEW.",
                timed_out=isinstance(exc, httpx.TimeoutException),
                fail_closed=True,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                provider=f"gemini:{self.model}",
            )


def build_default_judge(enable_remote: bool = False) -> LLMJudge:
    """Return GeminiAPIJudge if explicitly enabled with GEMINI_API_KEY, else LocalFallbackJudge."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if enable_remote and api_key:
        return GeminiAPIJudge(api_key=api_key)
    return LocalFallbackJudge()
