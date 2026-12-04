"""Core data models for the Yubi Voice Agent Audit pipeline."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
import hashlib
import json
from typing import Any

from pydantic import BaseModel, Field


class Speaker(str, Enum):
    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"


class EventType(str, Enum):
    UTTERANCE = "utterance"
    CONSENT_UPDATE = "consent_update"
    VERIFICATION_UPDATE = "verification_update"
    ESCALATION = "escalation"
    CALL_END = "call_end"


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class VerdictStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class CallEvent(BaseModel):
    """Single event in a voice call stream."""

    event_id: str
    seq: int
    turn_idx: int
    timestamp: datetime
    speaker: Speaker
    event_type: EventType = EventType.UTTERANCE
    text: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class CallRecord(BaseModel):
    """Complete voice call record with metadata and event stream."""

    call_id: str
    started_at: datetime
    timezone: str = "Asia/Kolkata"
    consent_state: bool = False
    verified_state: bool = False
    waiver_authorized: bool = False
    events: list[CallEvent] = Field(default_factory=list)
    ground_truth_violations: list[str] = Field(default_factory=list)
    adversarial_type: str = "none"

    def canonical_hash(self) -> str:
        """Compute deterministic content hash invariant to event arrival ordering."""
        canonical_events = sorted(
            (
                {
                    "event_id": e.event_id,
                    "seq": e.seq,
                    "turn_idx": e.turn_idx,
                    "timestamp": e.timestamp.isoformat(),
                    "speaker": e.speaker.value,
                    "event_type": e.event_type.value,
                    "text": e.text,
                    "metadata": e.metadata,
                }
                for e in self.events
            ),
            key=lambda x: (x["seq"], x["event_id"]),
        )
        payload = {
            "call_id": self.call_id,
            "started_at": self.started_at.isoformat(),
            "timezone": self.timezone,
            "consent_state": self.consent_state,
            "verified_state": self.verified_state,
            "waiver_authorized": self.waiver_authorized,
            "events": canonical_events,
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


class RuleViolation(BaseModel):
    """Detected policy violation (always stored with PII-redacted evidence)."""

    rule_id: str
    rule_name: str
    severity: Severity
    tier: str
    turn_idx: int | None = None
    confidence: float = 1.0
    evidence: str = ""
    detail: str = ""


class Tier2Result(BaseModel):
    """Result from Tier 2 LLM Judge (or local fallback)."""

    invoked: bool = False
    verdict: VerdictStatus | None = None
    violations: list[str] = Field(default_factory=list)
    reasoning: str = ""
    timed_out: bool = False
    fail_closed: bool = False
    latency_ms: float = 0.0
    provider: str = "none"


class AuditVerdict(BaseModel):
    """Final idempotent audit verdict for a single call."""

    call_id: str
    content_hash: str
    status: VerdictStatus
    violations: list[RuleViolation] = Field(default_factory=list)
    violated_rule_ids: list[str] = Field(default_factory=list)
    highest_tier_used: str = "tier0"
    tier0_ms: float = 0.0
    tier1_ms: float = 0.0
    tier2_ms: float = 0.0
    total_ms: float = 0.0
    tier1_scores: dict[str, float] = Field(default_factory=dict)
    tier2_result: Tier2Result | None = None
    fail_closed: bool = False
    human_review_sampled: bool = False
    review_stratum: str = "none"
    redacted_turns: list[dict[str, Any]] = Field(default_factory=list)
    fsm_trace: list[str] = Field(default_factory=list)
    adversarial_type: str = "none"
    ground_truth_violations: list[str] = Field(default_factory=list)
