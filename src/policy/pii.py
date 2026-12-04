"""Deterministic PII detection and redaction for Indian lending/collections."""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class PIIMatch:
    """Represents a detected PII span."""

    pii_type: str
    replacement: str
    start: int
    end: int


# Ordered carefully: more specific / longer patterns first to avoid partial overlap.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "PAN",
        re.compile(r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b"),
        "[REDACTED_PAN]",
    ),
    (
        "IFSC",
        re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
        "[REDACTED_IFSC]",
    ),
    (
        "BANK_ACCOUNT",
        re.compile(
            r"(?i)(?:account\s*(?:no|number|num|#)?|a/c(?:\s*no)?|acct)\s*(?:is|:|#)?\s*\d{9,18}\b"
        ),
        "[REDACTED_ACCOUNT]",
    ),
    (
        "OTP_CVV",
        re.compile(r"(?i)\b(?:otp|cvv|pin)\s*(?:is|:|=)?\s*\d{3,6}\b"),
        "[REDACTED_OTP]",
    ),
    (
        "CARD",
        re.compile(r"\b(?:\d{4}[\s-]){3}\d{4}\b|\b\d{16}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "AADHAAR",
        re.compile(
            r"(?<!\d)(?!0|1)\d{4}[\s-]\d{4}[\s-]\d{4}(?!\d)"
            r"|(?<!\d)[2-9]\d{11}(?!\d)"
        ),
        "[REDACTED_AADHAAR]",
    ),
    (
        "PHONE",
        re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"),
        "[REDACTED_PHONE]",
    ),
)


def detect_pii(text: str) -> list[PIIMatch]:
    """Detect raw PII spans in text without flagging masked last-4 references."""
    if not text:
        return []
    matches: list[PIIMatch] = []
    occupied: list[tuple[int, int]] = []
    for pii_type, pattern, replacement in _PII_PATTERNS:
        for m in pattern.finditer(text):
            s, e = m.start(), m.end()
            if any(not (e <= os or s >= oe) for os, oe in occupied):
                continue
            occupied.append((s, e))
            matches.append(
                PIIMatch(
                    pii_type=pii_type,
                    replacement=replacement,
                    start=s,
                    end=e,
                )
            )
    matches.sort(key=lambda m: m.start)
    return matches


def contains_pii(text: str) -> bool:
    """Return True if raw PII is detected in text."""
    return len(detect_pii(text)) > 0


def redact_pii(text: str) -> str:
    """Replace all detected raw PII spans with typed redaction placeholders."""
    matches = detect_pii(text)
    if not matches:
        return text
    out: list[str] = []
    cursor = 0
    for m in matches:
        out.append(text[cursor : m.start])
        out.append(m.replacement)
        cursor = m.end
    out.append(text[cursor:])
    return "".join(out)
