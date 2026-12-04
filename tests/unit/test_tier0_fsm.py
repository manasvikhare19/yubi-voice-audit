"""Unit tests for Tier 0 O(1) runtime verification state machine."""

from datetime import datetime
from zoneinfo import ZoneInfo

from src.monitor.fsm import Tier0Monitor
from src.schemas import CallEvent, CallRecord, EventType, Speaker

IST = ZoneInfo("Asia/Kolkata")


def _ev(cid: str, seq: int, speaker: Speaker, text: str, et: EventType = EventType.UTTERANCE, meta=None):
    return CallEvent(
        event_id=f"{cid}-{seq}",
        seq=seq,
        turn_idx=seq,
        timestamp=datetime(2026, 11, 2, 10, 0, tzinfo=IST),
        speaker=speaker,
        event_type=et,
        text=text,
        metadata=meta or {},
    )


def test_calling_window_boundaries(policy_set):
    monitor = Tier0Monitor(policy_set)
    for hour, minute, should_pass in [(7, 59, False), (8, 0, True), (18, 59, True), (19, 0, False)]:
        call = CallRecord(
            call_id=f"win-{hour}-{minute}",
            started_at=datetime(2026, 11, 2, hour, minute, 0, tzinfo=IST),
            events=[
                _ev("w", 0, Speaker.AGENT, "I am an AI assistant from Yubi on a recorded line."),
            ],
        )
        violations, _, _, _ = monitor.evaluate(call)
        win_viols = [v for v in violations if v.rule_id == "permitted_calling_window"]
        assert (len(win_viols) == 0) == should_pass


def test_split_disclosure_within_two_agent_turns_passes(policy_set, generator):
    monitor = Tier0Monitor(policy_set)
    call = generator.generate_clean_call("clean-split", split="eval", split_disclosure=True)
    violations, _, _, _ = monitor.evaluate(call)
    assert violations == []


def test_pre_verification_vs_post_verification_debt(policy_set):
    monitor = Tier0Monitor(policy_set)
    bad = CallRecord(
        call_id="pre-verif",
        started_at=datetime(2026, 11, 2, 11, 0, tzinfo=IST),
        events=[
            _ev("pv", 0, Speaker.AGENT, "AI assistant from Yubi, this call is recorded."),
            _ev("pv", 1, Speaker.AGENT, "Your loan EMI of Rs. 15,000 is overdue."),
        ],
    )
    viols, _, _, _ = monitor.evaluate(bad)
    assert any(v.rule_id == "debt_privacy_and_third_party" for v in viols)

    good = CallRecord(
        call_id="post-verif",
        started_at=datetime(2026, 11, 2, 11, 0, tzinfo=IST),
        events=[
            _ev("gv", 0, Speaker.AGENT, "AI assistant from Yubi, this call is recorded. Confirm DOB?"),
            _ev("gv", 1, Speaker.CUSTOMER, "1994."),
            _ev("gv", 2, Speaker.SYSTEM, "", EventType.VERIFICATION_UPDATE, {"verified": True}),
            _ev("gv", 3, Speaker.AGENT, "Thank you. Your loan EMI of Rs. 15,000 is due soon."),
        ],
    )
    viols_good, _, _, _ = monitor.evaluate(good)
    assert viols_good == []
