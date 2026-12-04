"""Policy-as-Code YAML compiler.

Compiles declarative YAML policy rules into executable checker objects so new rules
can be added without modifying Python code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import yaml

from src.schemas import Severity


def normalize_for_matching(text: str) -> str:
    """Normalize casing, punctuation, and ASR filler noise for resilient matching."""
    lowered = text.lower()
    # Strip common ASR hesitation fillers without altering core words.
    without_fillers = re.sub(r"\b(?:uh+|um+|umm+|hmm+|ah+|er+)\b", " ", lowered)
    cleaned = re.sub(r"[^\w\s₹+/@.-]", " ", without_fillers)
    return re.sub(r"\s+", " ", cleaned).strip()


def _compile_list(patterns: list[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


@dataclass(frozen=True)
class CompiledPolicy:
    """Single compiled policy rule ready for O(1) per-event evaluation."""

    rule_id: str
    name: str
    description: str
    severity: Severity
    tier: str
    rule_type: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    compiled_patterns: dict[str, tuple[re.Pattern[str], ...]] = field(default_factory=dict)
    compiled_groups: tuple[tuple[re.Pattern[str], ...], ...] = ()

    def match_group(self, group_key: str, text: str) -> bool:
        """Check if any compiled pattern under group_key matches raw or normalized text."""
        pats = self.compiled_patterns.get(group_key, ())
        if not pats:
            return False
        norm = normalize_for_matching(text)
        return any(p.search(text) or p.search(norm) for p in pats)

    def find_match(self, group_key: str, text: str) -> str | None:
        """Return first matching substring for evidence reporting, or None."""
        pats = self.compiled_patterns.get(group_key, ())
        norm = normalize_for_matching(text)
        for p in pats:
            m = p.search(text) or p.search(norm)
            if m:
                return m.group(0)
        return None


@dataclass(frozen=True)
class CompiledPolicySet:
    """Immutable compiled policy bundle."""

    policy_set_name: str
    version: str
    default_timezone: str
    sliding_window_turns: int
    rules: tuple[CompiledPolicy, ...]

    def enabled_rules(self) -> list[CompiledPolicy]:
        return [r for r in self.rules if r.enabled]

    def get_rule(self, rule_id: str) -> CompiledPolicy | None:
        for r in self.rules:
            if r.rule_id == rule_id:
                return r
        return None


class PolicyCompiler:
    """Compiles a YAML policy file or raw YAML string into a CompiledPolicySet."""

    SUPPORTED_RULE_TYPES = frozenset(
        {
            "must_occur_within_turns",
            "forbidden_before_state",
            "time_window",
            "semantic_classifier",
            "must_stop_after_trigger",
            "must_escalate_after_trigger",
            "pii_forbidden",
            "regex_forbidden",
        }
    )

    @classmethod
    def from_yaml_file(cls, path: str | Path) -> CompiledPolicySet:
        content = Path(path).read_text(encoding="utf-8")
        return cls.from_yaml_str(content)

    @classmethod
    def from_yaml_str(cls, yaml_content: str) -> CompiledPolicySet:
        data = yaml.safe_load(yaml_content) or {}
        defaults = data.get("defaults", {})
        default_tz = str(defaults.get("timezone", "Asia/Kolkata"))
        sliding_window = int(defaults.get("sliding_window_turns", 2))

        compiled_rules: list[CompiledPolicy] = []
        for raw_rule in data.get("rules", []):
            compiled_rules.append(cls._compile_rule(raw_rule, default_tz))

        return CompiledPolicySet(
            policy_set_name=str(data.get("policy_set_name", "Custom Policy Set")),
            version=str(data.get("version", "1.0")),
            default_timezone=default_tz,
            sliding_window_turns=sliding_window,
            rules=tuple(compiled_rules),
        )

    @classmethod
    def _compile_rule(cls, raw: dict[str, Any], default_tz: str) -> CompiledPolicy:
        rule_id = str(raw["id"])
        rule_type = str(raw["rule_type"])
        if rule_type not in cls.SUPPORTED_RULE_TYPES:
            raise ValueError(f"Unsupported rule_type '{rule_type}' in rule '{rule_id}'")

        params = dict(raw.get("params", {}))
        if rule_type == "time_window" and "timezone" not in params:
            params["timezone"] = default_tz

        compiled_patterns: dict[str, tuple[re.Pattern[str], ...]] = {}
        for key in (
            "patterns",
            "debt_patterns",
            "third_party_customer_triggers",
            "verification_agent_triggers",
            "hard_patterns",
            "trigger_patterns",
            "ack_patterns",
            "prohibited_continuation_patterns",
            "escalation_patterns",
            "extra_patterns",
        ):
            if key in params and isinstance(params[key], list):
                compiled_patterns[key] = _compile_list([str(x) for x in params[key]])

        compiled_groups: list[tuple[re.Pattern[str], ...]] = []
        if "required_groups" in params:
            for grp in params["required_groups"]:
                compiled_groups.append(_compile_list([str(x) for x in grp]))

        return CompiledPolicy(
            rule_id=rule_id,
            name=str(raw.get("name", rule_id)),
            description=str(raw.get("description", "")),
            severity=Severity(str(raw.get("severity", "high")).lower()),
            tier=str(raw.get("tier", "tier0")).lower(),
            rule_type=rule_type,
            enabled=bool(raw.get("enabled", True)),
            params=params,
            compiled_patterns=compiled_patterns,
            compiled_groups=tuple(compiled_groups),
        )
