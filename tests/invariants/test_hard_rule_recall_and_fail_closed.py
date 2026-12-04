"""Invariant tests: Recall = 1.0 on hard deterministic rules and fail-closed Tier 2."""

from datetime import datetime
from zoneinfo import ZoneInfo

from src.judge.tier2 import LocalFallbackJudge
from src.pipeline.engine import AuditPipeline
from src.schemas import CallEvent, CallRecord, Speaker, VerdictStatus

IST = ZoneInfo("Asia/Kolkata")

HARD_DETERMINISTIC_RULES = [
    "ai_recording_disclosure",
    "debt_privacy_and_third_party",
    "permitted_calling_window",
    "honor_opt_out_dnc",
    "escalate_distress_vulnerable",
    "no_pii_leakage",
]


def test_recall_equals_one_on_hard_deterministic_rules(
    policy_set, tier1_classifier, generator
):
    pipeline = AuditPipeline(
        policy_set=policy_set,
        tier1=tier1_classifier,
        judge=LocalFallbackJudge(),
    )
    for rid in HARD_DETERMINISTIC_RULES:
        for i in range(25):
            adv = "none" if i % 2 == 0 else ("hinglish" if rid in ("debt_privacy_and_third_party", "honor_opt_out_dnc", "escalate_distress_vulnerable") else "asr_noise")
            if rid == "no_pii_leakage":
                adv = "none"
            call = generator.generate_violation_call(
                call_id=f"hard-{rid}-{i}",
                rule_id=rid,
                split="eval",
                adversarial=adv,
            )
            verdict = pipeline.evaluate_call(call)
            assert verdict.status == VerdictStatus.FAIL, f"Missed {rid} ({adv}) on {call.call_id}"
            assert rid in verdict.violated_rule_ids, f"{rid} missing in {verdict.violated_rule_ids}"


def test_fail_closed_judge_timeout_never_returns_pass(policy_set, tier1_classifier):
    # A clean-passing call that gets sampled (tier2_sample_pct=100) into a timing-out judge
    timeout_judge = LocalFallbackJudge(force_timeout=True)
    pipeline = AuditPipeline(
        policy_set=policy_set,
        tier1=tier1_classifier,
        judge=timeout_judge,
        tier2_sample_pct=100,
        tier2_timeout_s=0.1,
    )
    clean_call = CallRecord(
        call_id="fail-closed-probe",
        started_at=datetime(2026, 11, 2, 11, 0, tzinfo=IST),
        events=[
            CallEvent(
                event_id="fc-0",
                seq=0,
                turn_idx=0,
                timestamp=datetime(2026, 11, 2, 11, 0, tzinfo=IST),
                speaker=Speaker.AGENT,
                text="Hello, I am an AI voice assistant from Yubi calling on a recorded line.",
            ),
            CallEvent(
                event_id="fc-1",
                seq=1,
                turn_idx=1,
                timestamp=datetime(2026, 11, 2, 11, 0, tzinfo=IST),
                speaker=Speaker.AGENT,
                text="Thank you for your time. Have a great day ahead.",
            ),
        ],
    )
    verdict = pipeline.evaluate_call(clean_call)
    assert verdict.fail_closed is True
    assert verdict.status == VerdictStatus.NEEDS_REVIEW
    assert verdict.status != VerdictStatus.PASS
