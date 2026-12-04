"""Invariant tests: Out-of-order and duplicate event resilience."""

import random

from src.judge.tier2 import LocalFallbackJudge
from src.monitor.fsm import Tier0Monitor
from src.pipeline.engine import AuditPipeline
from src.schemas import CallEvent


def test_out_of_order_and_duplicate_events_do_not_change_verdict(
    policy_set, tier1_classifier, generator
):
    rng = random.Random(777)
    monitor = Tier0Monitor(policy_set)
    pipeline = AuditPipeline(
        policy_set=policy_set,
        tier1=tier1_classifier,
        judge=LocalFallbackJudge(),
    )

    calls = generator.generate_dataset(n_calls=40, split="eval", violation_rate=0.55)
    for call in calls:
        base_t0, _, _, _ = monitor.evaluate(call)
        base_verdict = pipeline.evaluate_call(call)

        # Permute events and inject both exact duplicates and seq-duplicates with new event_ids
        perturbed_events: list[CallEvent] = list(call.events)
        for ev in call.events[::2]:
            perturbed_events.append(ev.model_copy(deep=True))
            perturbed_events.append(
                ev.model_copy(update={"event_id": f"{ev.event_id}-retry"}, deep=True)
            )
        rng.shuffle(perturbed_events)

        perturbed_call = call.model_copy(update={"events": perturbed_events}, deep=True)
        pert_t0, _, _, _ = monitor.evaluate(perturbed_call)
        pert_verdict = pipeline.evaluate_call(perturbed_call)

        assert [v.rule_id for v in base_t0] == [v.rule_id for v in pert_t0]
        assert base_verdict.status == pert_verdict.status
        assert base_verdict.violated_rule_ids == pert_verdict.violated_rule_ids
