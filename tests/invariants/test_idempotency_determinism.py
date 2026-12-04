"""Invariant tests: Idempotency and Determinism."""

from pathlib import Path

from src.judge.tier2 import LocalFallbackJudge
from src.monitor.fsm import Tier0Monitor
from src.pipeline.engine import AuditPipeline
from src.pipeline.store import AuditStore


def test_idempotency_replay_yields_single_verdict_in_sqlite(
    tmp_path: Path, policy_set, tier1_classifier, generator
):
    calls = generator.generate_dataset(n_calls=25, split="eval", violation_rate=0.5)
    db_path = tmp_path / "idempotent.db"
    store = AuditStore(db_path)
    try:
        pipeline = AuditPipeline(
            policy_set=policy_set,
            tier1=tier1_classifier,
            judge=LocalFallbackJudge(),
            store=store,
            num_shards=4,
            queue_capacity=8,
        )
        # Replay the exact same batch 3 times, including duplicate call_ids within a single batch
        first_verdicts, _ = pipeline.process_batch(calls)
        second_verdicts, _ = pipeline.process_batch(calls + calls[:10])

        assert store.count() == len(calls)
        assert len(first_verdicts) == len(calls)
        assert len(second_verdicts) == len(calls)
        for v1, v2 in zip(first_verdicts, second_verdicts):
            assert v1.call_id == v2.call_id
            assert v1.status == v2.status
            assert v1.violated_rule_ids == v2.violated_rule_ids
            assert v1.content_hash == v2.content_hash
    finally:
        store.close()


def test_tier0_determinism_across_repeated_runs(policy_set, generator):
    monitor = Tier0Monitor(policy_set)
    calls = generator.generate_dataset(n_calls=40, split="eval", violation_rate=0.5)
    run_a = [([v.rule_id for v in monitor.evaluate(c)[0]], monitor.evaluate(c)[1]) for c in calls]
    run_b = [([v.rule_id for v in monitor.evaluate(c)[0]], monitor.evaluate(c)[1]) for c in calls]
    assert run_a == run_b
