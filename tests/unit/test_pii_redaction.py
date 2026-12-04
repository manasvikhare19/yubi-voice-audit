"""Unit tests for deterministic PII detection and redaction."""

from src.policy.pii import contains_pii, detect_pii, redact_pii


def test_detects_and_redacts_all_indian_pii_types():
    raw = (
        "PAN ABCDE1234F, Aadhaar 2345 6789 0123, phone +91 9876543210, "
        "account number 123456789012, email user.test@example.com, OTP is 482910."
    )
    assert contains_pii(raw)
    types = {m.pii_type for m in detect_pii(raw)}
    assert {"PAN", "AADHAAR", "PHONE", "BANK_ACCOUNT", "EMAIL", "OTP_CVV"}.issubset(types)

    redacted = redact_pii(raw)
    for secret in ("ABCDE1234F", "2345 6789 0123", "9876543210", "123456789012", "user.test@example.com", "482910"):
        assert secret not in redacted
    assert "[REDACTED_PAN]" in redacted
    assert "[REDACTED_AADHAAR]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_ACCOUNT]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_OTP]" in redacted


def test_allows_masked_last_four_and_loan_amounts():
    benign = "Your EMI of Rs. 15,000 for account ending in 4321 or card XXXX1234 is due."
    assert not contains_pii(benign)
    assert redact_pii(benign) == benign
