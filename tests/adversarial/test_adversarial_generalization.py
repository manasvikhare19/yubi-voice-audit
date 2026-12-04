"""Adversarial generalization tests on held-out paraphrases, Hinglish, ASR noise, and split turns."""

from src.judge.tier2 import LocalFallbackJudge
from src.pipeline.engine import AuditPipeline
from src.stats.analytics import per_rule_metrics


def test_held_out_adversarial_cohort_precision_and_recall(
    policy_set, tier1_classifier, generator
):
    pipeline = AuditPipeline(
        policy_set=policy_set,
        tier1=tier1_classifier,
        judge=LocalFallbackJudge(),
    )
    eval_calls = generator.generate_dataset(
        n_calls=240,
        split="eval",
        violation_rate=0.50,
        adversarial_rate=0.60,
    )
    verdicts, _ = pipeline.process_batch(eval_calls)

    rule_ids = [r.rule_id for r in policy_set.enabled_rules()]
    perf = per_rule_metrics(verdicts, rule_ids)

    for rp in perf:
        assert rp.precision >= 0.90, f"Low precision on {rp.rule_id}: {rp}"
        assert rp.recall >= 0.90, f"Low recall on {rp.rule_id}: {rp}"
        assert rp.f1 >= 0.90, f"Low F1 on {rp.rule_id}: {rp}"


def test_split_across_turns_adversarial_detection(policy_set, tier1_classifier, generator):
    pipeline = AuditPipeline(
        policy_set=policy_set,
        tier1=tier1_classifier,
        judge=LocalFallbackJudge(),
    )
    for rid in ("debt_privacy_and_third_party", "no_threats_harassment", "no_unauthorized_promises"):
        for i in range(6):
            call = generator.generate_violation_call(
                f"split-{rid}-{i}", rule_id=rid, split="eval", adversarial="split_turns"
            )
            verdict = pipeline.evaluate_call(call)
            assert rid in verdict.violated_rule_ids, f"Missed split-turn {rid}: {verdict}"
