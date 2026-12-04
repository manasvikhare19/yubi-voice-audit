"""Unit tests for Tier 2 LLM Judge and fail-closed timeout handling."""

from src.judge.tier2 import LocalFallbackJudge
from src.schemas import VerdictStatus


def test_local_fallback_judge_passes_clean_and_catches_subtle_paraphrase(
    policy_set, tier1_classifier, generator
):
    judge = LocalFallbackJudge()
    clean = generator.generate_clean_call("j-clean", split="eval")
    t1_clean = tier1_classifier.evaluate(clean, policy_set)
    res_clean = judge.evaluate(clean, policy_set, t1_clean, timeout_s=1.0)
    assert res_clean.verdict == VerdictStatus.PASS
    assert not res_clean.fail_closed

    subtle = generator.generate_violation_call(
        "j-subtle", rule_id="no_threats_harassment", split="eval", adversarial="paraphrase"
    )
    t1_subtle = tier1_classifier.evaluate(subtle, policy_set)
    res_subtle = judge.evaluate(subtle, policy_set, t1_subtle, timeout_s=1.0)
    assert res_subtle.verdict == VerdictStatus.FAIL
    assert "no_threats_harassment" in res_subtle.violations


def test_local_judge_timeout_fails_closed(policy_set, tier1_classifier, generator):
    judge = LocalFallbackJudge(simulated_delay_s=0.5)
    clean = generator.generate_clean_call("j-timeout", split="eval")
    t1 = tier1_classifier.evaluate(clean, policy_set)
    res = judge.evaluate(clean, policy_set, t1, timeout_s=0.05)
    assert res.timed_out is True
    assert res.fail_closed is True
    assert res.verdict == VerdictStatus.NEEDS_REVIEW
