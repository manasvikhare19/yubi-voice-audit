"""Unit tests for YAML Policy-as-Code compiler and live rule adaptation."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.monitor.fsm import Tier0Monitor
from src.policy.compiler import PolicyCompiler
from src.schemas import CallEvent, CallRecord, Speaker

IST = ZoneInfo("Asia/Kolkata")


def test_default_policy_loads_all_eight_rules(policy_set):
    ids = {r.rule_id for r in policy_set.enabled_rules()}
    expected = {
        "ai_recording_disclosure",
        "debt_privacy_and_third_party",
        "permitted_calling_window",
        "no_threats_harassment",
        "no_unauthorized_promises",
        "honor_opt_out_dnc",
        "escalate_distress_vulnerable",
        "no_pii_leakage",
    }
    assert expected.issubset(ids)


def test_live_yaml_rule_adaptation_requires_zero_code_changes():
    custom_yaml = """
version: "1.1"
policy_set_name: "Live Adapted Policy"
defaults:
  timezone: "Asia/Kolkata"
  sliding_window_turns: 2
rules:
  - id: no_sunday_calls
    name: "No Sunday Collections"
    severity: high
    tier: tier0
    rule_type: time_window
    params:
      start_hour: 8
      end_hour: 19
      forbidden_days: [6]
  - id: no_cryptocurrency_demands
    name: "No Crypto Demands"
    severity: critical
    tier: tier0
    rule_type: regex_forbidden
    params:
      speaker: agent
      patterns:
        - '\\b(?:bitcoin|crypto|usdt)\\b'
"""
    compiled = PolicyCompiler.from_yaml_str(custom_yaml)
    monitor = Tier0Monitor(compiled)

    # 2026-11-01 is a Sunday (weekday == 6)
    sunday_call = CallRecord(
        call_id="live-rule-1",
        started_at=datetime(2026, 11, 1, 11, 0, tzinfo=IST),
        events=[
            CallEvent(
                event_id="e1",
                seq=0,
                turn_idx=0,
                timestamp=datetime(2026, 11, 1, 11, 0, tzinfo=IST),
                speaker=Speaker.AGENT,
                text="Please pay your EMI using USDT crypto wallet.",
            )
        ],
    )
    violations, _, _, _ = monitor.evaluate(sunday_call)
    violated_ids = {v.rule_id for v in violations}
    assert violated_ids == {"no_sunday_calls", "no_cryptocurrency_demands"}


def test_unsupported_rule_type_raises_value_error():
    bad_yaml = """
rules:
  - id: bad_rule
    rule_type: unknown_magic
"""
    with pytest.raises(ValueError, match="Unsupported rule_type"):
        PolicyCompiler.from_yaml_str(bad_yaml)
