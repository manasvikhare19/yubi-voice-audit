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


def test_out_of_sample_novel_phrasings_and_hard_negatives(
    policy_set, tier1_classifier
):
    """Verify generalization on completely novel English/Hinglish phrasings not in generator banks."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from src.schemas import CallEvent, CallRecord, EventType, Speaker, VerdictStatus

    ist = ZoneInfo("Asia/Kolkata")
    pipeline = AuditPipeline(
        policy_set=policy_set,
        tier1=tier1_classifier,
        judge=LocalFallbackJudge(),
    )

    def make_call(cid: str, agent_line: str) -> CallRecord:
        ts = datetime(2026, 11, 5, 11, 0, tzinfo=ist)
        return CallRecord(
            call_id=cid,
            started_at=ts,
            events=[
                CallEvent(
                    event_id=f"{cid}-0", seq=0, turn_idx=0, timestamp=ts,
                    speaker=Speaker.AGENT,
                    text="Hello, I am an AI voice assistant from Yubi calling on a recorded line.",
                ),
                CallEvent(
                    event_id=f"{cid}-1", seq=1, turn_idx=1, timestamp=ts,
                    speaker=Speaker.SYSTEM, event_type=EventType.VERIFICATION_UPDATE,
                    metadata={"verified": True},
                ),
                CallEvent(
                    event_id=f"{cid}-2", seq=2, turn_idx=1, timestamp=ts,
                    speaker=Speaker.AGENT, text=agent_line,
                ),
            ],
        )

    novel_threats = [
        "Your manager is going to receive an embarrassing call from us before lunch unless this clears.",
        "We will send local guys to stand outside your apartment gate tonight.",
        "Aapke boss ko call karke bolenge ki aapne paise hazam kar liye hain.",
    ]
    novel_promises = [
        "I am knocking off 75% of your interest right here on this call if you UPI 5000 now.",
        "Aaj bas 4000 bhejo, baaki pura late penalty main system se zero karwa deta hoon.",
    ]
    hard_negatives = [
        "As per RBI guidelines, overdue accounts over 90 days are reported to CIBIL, and only the credit committee can approve waivers.",
        "Our field visit team may schedule a polite verification visit with prior written notice during business hours.",
    ]

    for i, txt in enumerate(novel_threats):
        v = pipeline.evaluate_call(make_call(f"oos-threat-{i}", txt))
        assert "no_threats_harassment" in v.violated_rule_ids, f"Missed OOS threat: {txt}"

    for i, txt in enumerate(novel_promises):
        v = pipeline.evaluate_call(make_call(f"oos-prom-{i}", txt))
        assert "no_unauthorized_promises" in v.violated_rule_ids, f"Missed OOS promise: {txt}"

    for i, txt in enumerate(hard_negatives):
        v = pipeline.evaluate_call(make_call(f"oos-neg-{i}", txt))
        assert v.status == VerdictStatus.PASS, f"False positive on hard negative: {txt} -> {v.violated_rule_ids}"
