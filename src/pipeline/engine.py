"""Sharded, backpressure-aware 3-tier cascade audit pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
import time
import zlib

from src.classifiers.tier1 import Tier1Classifier
from src.judge.tier2 import LLMJudge, build_default_judge
from src.monitor.fsm import Tier0Monitor
from src.pipeline.store import AuditStore
from src.policy.compiler import CompiledPolicySet
from src.policy.pii import redact_pii
from src.schemas import (
    AuditVerdict,
    CallRecord,
    EventType,
    RuleViolation,
    Severity,
    Tier2Result,
    VerdictStatus,
)


@dataclass
class PipelineMetrics:
    """Operational telemetry from sharded pipeline execution."""

    submitted: int = 0
    processed: int = 0
    deduplicated_skips: int = 0
    backpressure_waits: int = 0
    max_queue_depth_seen: int = 0
    wall_time_s: float = 0.0


def _deterministic_bucket(call_id: str, salt: str) -> int:
    """Return deterministic bucket in [0, 99] for reproducible sampling."""
    return zlib.crc32(f"{salt}:{call_id}".encode("utf-8")) % 100


class AuditPipeline:
    """Orchestrates Tier 0 -> Tier 1 -> Tier 2 cascade across sharded bounded queues."""

    def __init__(
        self,
        policy_set: CompiledPolicySet,
        tier1: Tier1Classifier,
        judge: LLMJudge | None = None,
        store: AuditStore | None = None,
        num_shards: int = 4,
        queue_capacity: int = 64,
        tier2_sample_pct: int = 2,
        tier2_timeout_s: float = 2.0,
    ) -> None:
        self.policy_set = policy_set
        self.tier0 = Tier0Monitor(policy_set)
        self.tier1 = tier1
        self.judge = judge or build_default_judge(enable_remote=False)
        self.store = store
        self.num_shards = max(1, num_shards)
        self.queue_capacity = max(1, queue_capacity)
        self.tier2_sample_pct = max(0, min(100, tier2_sample_pct))
        self.tier2_timeout_s = tier2_timeout_s

    @staticmethod
    def shard_for_call(call_id: str, num_shards: int) -> int:
        return zlib.crc32(call_id.encode("utf-8")) % num_shards

    def evaluate_call(self, call: CallRecord) -> AuditVerdict:
        """Run the 3-tier cascade synchronously for one CallRecord (idempotent)."""
        t_start = time.perf_counter()
        content_hash = call.canonical_hash()

        # Idempotency short-circuit if already persisted with identical content_hash
        if self.store is not None:
            existing = self.store.get_by_call_id(call.call_id)
            if existing is not None and existing.content_hash == content_hash:
                return existing

        # --- Tier 0: Deterministic O(1) FSM ---
        t0_violations, fsm_trace, tier0_ms, _ = self.tier0.evaluate(call)
        violations: list[RuleViolation] = list(t0_violations)
        violated_ids = {v.rule_id for v in violations}
        highest_tier = "tier0"

        # --- Tier 1: Lightweight Calibrated Semantic Classifier ---
        t1_pred = self.tier1.evaluate(
            call=call,
            policy_set=self.policy_set,
            already_violated_rules=violated_ids,
        )
        if t1_pred.violations:
            for v in t1_pred.violations:
                if v.rule_id not in violated_ids:
                    violations.append(v)
                    violated_ids.add(v.rule_id)
        if t1_pred.class_probs:
            highest_tier = "tier1"

        # --- Tier 2: Pluggable LLM Judge (escalated gray-zone or deterministic sample) ---
        tier2_res: Tier2Result | None = None
        tier2_ms = 0.0
        sampled_for_audit = _deterministic_bucket(call.call_id, "t2_audit") < self.tier2_sample_pct
        should_invoke_tier2 = t1_pred.escalate_to_tier2 or (
            not violations and sampled_for_audit
        )

        if should_invoke_tier2:
            highest_tier = "tier2"
            tier2_res = self.judge.evaluate(
                call=call,
                policy_set=self.policy_set,
                tier1_pred=t1_pred,
                timeout_s=self.tier2_timeout_s,
            )
            tier2_ms = tier2_res.latency_ms
            if tier2_res.verdict == VerdictStatus.FAIL:
                for rid in tier2_res.violations:
                    if rid not in violated_ids:
                        rule = self.policy_set.get_rule(rid)
                        violations.append(
                            RuleViolation(
                                rule_id=rid,
                                rule_name=rule.name if rule else rid,
                                severity=rule.severity if rule else Severity.HIGH,
                                tier="tier2",
                                turn_idx=None,
                                confidence=0.90,
                                evidence=redact_pii(tier2_res.reasoning),
                                detail=redact_pii(tier2_res.reasoning),
                            )
                        )
                        violated_ids.add(rid)

        # --- Final Verdict & Fail-Closed Guarantee ---
        fail_closed = bool(tier2_res and tier2_res.fail_closed)
        if violations:
            status = VerdictStatus.FAIL
        elif fail_closed or (tier2_res and tier2_res.verdict == VerdictStatus.NEEDS_REVIEW):
            status = VerdictStatus.NEEDS_REVIEW
            fail_closed = True
        else:
            status = VerdictStatus.PASS

        # --- Stratified Sampling for Human Review ---
        human_sampled, stratum = self._stratified_review_sample(
            call_id=call.call_id,
            status=status,
            violations=violations,
            escalated_gray=t1_pred.escalate_to_tier2,
        )

        ordered_events = sorted(call.events, key=lambda e: (e.seq, e.event_id))
        redacted_turns = [
            {
                "seq": ev.seq,
                "turn_idx": ev.turn_idx,
                "speaker": ev.speaker.value,
                "event_type": ev.event_type.value,
                "text": redact_pii(ev.text),
            }
            for ev in ordered_events
            if ev.event_type == EventType.UTTERANCE or ev.metadata
        ]

        total_ms = (time.perf_counter() - t_start) * 1000.0
        verdict = AuditVerdict(
            call_id=call.call_id,
            content_hash=content_hash,
            status=status,
            violations=violations,
            violated_rule_ids=sorted(violated_ids),
            highest_tier_used=highest_tier,
            tier0_ms=round(tier0_ms, 4),
            tier1_ms=round(t1_pred.latency_ms, 4),
            tier2_ms=round(tier2_ms, 4),
            total_ms=round(total_ms, 4),
            tier1_scores={k: round(v, 4) for k, v in t1_pred.class_probs.items()},
            tier2_result=tier2_res,
            fail_closed=fail_closed,
            human_review_sampled=human_sampled,
            review_stratum=stratum,
            redacted_turns=redacted_turns,
            fsm_trace=[redact_pii(t) for t in fsm_trace],
            adversarial_type=call.adversarial_type,
            ground_truth_violations=list(call.ground_truth_violations),
        )

        if self.store is not None:
            stored, _ = self.store.upsert_idempotent(verdict)
            return stored
        return verdict

    @staticmethod
    def _stratified_review_sample(
        call_id: str,
        status: VerdictStatus,
        violations: list[RuleViolation],
        escalated_gray: bool,
    ) -> tuple[bool, str]:
        bucket = _deterministic_bucket(call_id, "human_review")
        if status == VerdictStatus.NEEDS_REVIEW:
            return True, "needs_review_fail_closed"
        if status == VerdictStatus.FAIL:
            has_critical = any(v.severity == Severity.CRITICAL for v in violations)
            if has_critical:
                return True, "critical_fail"
            return (bucket < 50), "standard_fail"
        if escalated_gray:
            return (bucket < 25), "gray_zone_pass"
        return (bucket < 2), "baseline_pass"

    def process_batch(self, calls: list[CallRecord]) -> tuple[list[AuditVerdict], PipelineMetrics]:
        """Process calls across sharded worker threads with bounded backpressure queues."""
        t0 = time.perf_counter()
        shards: list[queue.Queue[CallRecord | None]] = [
            queue.Queue(maxsize=self.queue_capacity) for _ in range(self.num_shards)
        ]
        results_lock = threading.Lock()
        results_by_id: dict[str, AuditVerdict] = {}
        errors: list[BaseException] = []
        metrics = PipelineMetrics()
        metrics_lock = threading.Lock()

        def worker(shard_q: queue.Queue[CallRecord | None]) -> None:
            while True:
                item = shard_q.get()
                try:
                    if item is None:
                        return
                    verdict = self.evaluate_call(item)
                    with results_lock:
                        results_by_id[item.call_id] = verdict
                    with metrics_lock:
                        metrics.processed += 1
                except BaseException as exc:  # pragma: no cover - surfaced below
                    with results_lock:
                        errors.append(exc)
                finally:
                    shard_q.task_done()

        threads = [
            threading.Thread(target=worker, args=(q,), daemon=True)
            for q in shards
        ]
        for th in threads:
            th.start()

        for call in calls:
            sid = self.shard_for_call(call.call_id, self.num_shards)
            q = shards[sid]
            qsize = q.qsize()
            if qsize >= self.queue_capacity:
                metrics.backpressure_waits += 1
            if qsize > metrics.max_queue_depth_seen:
                metrics.max_queue_depth_seen = qsize
            q.put(call, block=True)
            metrics.submitted += 1

        for q in shards:
            q.put(None, block=True)
        for th in threads:
            th.join()

        if errors:
            raise RuntimeError(f"Worker failure during sharded batch processing: {errors[0]}") from errors[0]

        metrics.wall_time_s = time.perf_counter() - t0
        # Preserve caller's call_id ordering (deduplicated if same call_id submitted twice)
        seen: set[str] = set()
        ordered_results: list[AuditVerdict] = []
        for c in calls:
            if c.call_id in seen:
                metrics.deduplicated_skips += 1
                continue
            seen.add(c.call_id)
            if c.call_id in results_by_id:
                ordered_results.append(results_by_id[c.call_id])
        return ordered_results, metrics
