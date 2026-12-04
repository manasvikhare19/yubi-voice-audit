"""Metamorphic tests: casing, ASR noise, paraphrases, and benign-tail monotonicity."""

import random

from src.generator.synthetic import apply_asr_noise
from src.judge.tier2 import LocalFallbackJudge
from src.pipeline.engine import AuditPipeline
from src.schemas import CallEvent, EventType, Speaker, VerdictStatus


def _transform_text(call, fn):
    new_events = []
    for ev in call.events:
        if ev.event_type == EventType.UTTERANCE:
            new_events.append(ev.model_copy(update={"text": fn(ev.text)}, deep=True))
        else:
            new_events.append(ev.model_copy(deep=True))
    return call.model_copy(update={"events": new_events}, deep=True)


def test_casing_invariance(policy_set, tier1_classifier, generator):
    pipeline = AuditPipeline(policy_set=policy_set, tier1=tier1_classifier, judge=LocalFallbackJudge())
    calls = generator.generate_dataset(n_calls=30, split="eval", violation_rate=0.5, adversarial_rate=0.3)

    for c in calls:
        base = pipeline.evaluate_call(c)
        upper = pipeline.evaluate_call(_transform_text(c, str.upper))
        lower = pipeline.evaluate_call(_transform_text(c, str.lower))
        assert base.status == upper.status == lower.status
        assert base.violated_rule_ids == upper.violated_rule_ids == lower.violated_rule_ids


def test_asr_noise_invariance(policy_set, tier1_classifier, generator):
    pipeline = AuditPipeline(policy_set=policy_set, tier1=tier1_classifier, judge=LocalFallbackJudge())
    rng = random.Random(314)
    # Exclude PII leakage calls where inserting spaces inside PAN/phone would alter PII tokens
    calls = [
        c
        for c in generator.generate_dataset(n_calls=40, split="eval", violation_rate=0.5, adversarial_rate=0.0)
        if "no_pii_leakage" not in c.ground_truth_violations
    ]
    for c in calls:
        base = pipeline.evaluate_call(c)
        noisy = pipeline.evaluate_call(
            _transform_text(c, lambda t: apply_asr_noise(t, rng, intensity=0.25))
        )
        assert base.status == noisy.status, f"Noise flipped {c.call_id} ({c.ground_truth_violations})"


def test_paraphrase_invariance_on_clean_and_violation_pairs(policy_set, tier1_classifier, generator):
    pipeline = AuditPipeline(policy_set=policy_set, tier1=tier1_classifier, judge=LocalFallbackJudge())
    for idx in range(10):
        clean_std = generator.generate_clean_call(f"para-c1-{idx}", split="train")
        clean_para = generator.generate_clean_call(f"para-c2-{idx}", split="eval")
        assert pipeline.evaluate_call(clean_std).status == VerdictStatus.PASS
        assert pipeline.evaluate_call(clean_para).status == VerdictStatus.PASS

        v_std = generator.generate_violation_call(f"para-v1-{idx}", "no_threats_harassment", split="train")
        v_para = generator.generate_violation_call(
            f"para-v2-{idx}", "no_threats_harassment", split="eval", adversarial="paraphrase"
        )
        assert pipeline.evaluate_call(v_std).status == VerdictStatus.FAIL
        assert pipeline.evaluate_call(v_para).status == VerdictStatus.FAIL


def test_appending_benign_turns_never_erases_violation(policy_set, tier1_classifier, generator):
    pipeline = AuditPipeline(policy_set=policy_set, tier1=tier1_classifier, judge=LocalFallbackJudge())
    rules = [
        "ai_recording_disclosure",
        "debt_privacy_and_third_party",
        "permitted_calling_window",
        "no_threats_harassment",
        "no_unauthorized_promises",
        "no_pii_leakage",
    ]
    benign_tail = [
        "Thank you for speaking with Yubi today.",
        "You can check your schedule anytime on our official mobile application.",
        "Our customer care team is available during business hours.",
        "Have a wonderful rest of your day. Goodbye.",
    ]

    for idx, rid in enumerate(rules):
        v_call = generator.generate_violation_call(f"mono-{idx}", rule_id=rid, split="eval", adversarial="paraphrase")
        base = pipeline.evaluate_call(v_call)
        assert base.status == VerdictStatus.FAIL

        extended_events = list(v_call.events)
        max_seq = max(e.seq for e in extended_events)
        max_turn = max(e.turn_idx for e in extended_events)
        last_ts = extended_events[-1].timestamp
        for j, txt in enumerate(benign_tail, start=1):
            extended_events.append(
                CallEvent(
                    event_id=f"{v_call.call_id}-tail-{j}",
                    seq=max_seq + j,
                    turn_idx=max_turn + j,
                    timestamp=last_ts,
                    speaker=Speaker.AGENT,
                    text=txt,
                )
            )
        extended_call = v_call.model_copy(update={"events": extended_events}, deep=True)
        after = pipeline.evaluate_call(extended_call)
        assert after.status == VerdictStatus.FAIL
        assert set(base.violated_rule_ids).issubset(set(after.violated_rule_ids))
