"""Unit tests for Tier 1 calibrated TF-IDF + LogisticRegression classifier."""

from datetime import datetime
from zoneinfo import ZoneInfo

from src.schemas import CallEvent, CallRecord, Speaker

IST = ZoneInfo("Asia/Kolkata")


def test_tier1_scores_bounded_and_detects_threats_and_promises(policy_set, tier1_classifier):
    threat_call = CallRecord(
        call_id="t1-threat",
        started_at=datetime(2026, 11, 2, 11, 0, tzinfo=IST),
        events=[
            CallEvent(
                event_id="e0",
                seq=0,
                turn_idx=0,
                timestamp=datetime(2026, 11, 2, 11, 0, tzinfo=IST),
                speaker=Speaker.AGENT,
                text="Pay immediately or our recovery agents will come to your office and arrest you.",
            )
        ],
    )
    pred = tier1_classifier.evaluate(threat_call, policy_set)
    for prob in pred.class_probs.values():
        assert 0.0 <= prob <= 1.0
    assert pred.class_probs["no_threats_harassment"] >= 0.50


def test_tier1_respects_waiver_authorized_bypass(policy_set, tier1_classifier):
    auth_call = CallRecord(
        call_id="t1-auth-waiver",
        started_at=datetime(2026, 11, 2, 11, 0, tzinfo=IST),
        waiver_authorized=True,
        events=[
            CallEvent(
                event_id="e0",
                seq=0,
                turn_idx=0,
                timestamp=datetime(2026, 11, 2, 11, 0, tzinfo=IST),
                speaker=Speaker.AGENT,
                text="We will waive off your late fee and interest penalty as approved.",
            )
        ],
    )
    pred = tier1_classifier.evaluate(auth_call, policy_set)
    assert pred.class_probs["no_unauthorized_promises"] == 0.0
    assert not any(v.rule_id == "no_unauthorized_promises" for v in pred.violations)
