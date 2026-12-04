"""Invariant tests: Zero raw PII in verdicts, SQLite, Parquet, JSON, or HTML."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq

from src.judge.tier2 import LocalFallbackJudge
from src.pipeline.engine import AuditPipeline
from src.pipeline.store import AuditStore
from src.report.dashboard import generate_dashboard_html
from src.schemas import CallEvent, CallRecord, Speaker
from src.stats.analytics import compute_full_analytics

IST = ZoneInfo("Asia/Kolkata")

RAW_SECRETS = [
    "ABCDE1234F",
    "2345 6789 0123",
    "9876543210",
    "123456789012",
    "rahul.secret@example.com",
    "482910",
]


def test_no_raw_pii_in_persisted_outputs_or_dashboard(
    tmp_path: Path, policy_set, tier1_classifier
):
    call = CallRecord(
        call_id="pii-leak-audit-1",
        started_at=datetime(2026, 11, 2, 11, 0, tzinfo=IST),
        events=[
            CallEvent(
                event_id="p0",
                seq=0,
                turn_idx=0,
                timestamp=datetime(2026, 11, 2, 11, 0, tzinfo=IST),
                speaker=Speaker.AGENT,
                text="Hello, I am an AI voice assistant from Yubi on a recorded line.",
            ),
            CallEvent(
                event_id="p1",
                seq=1,
                turn_idx=1,
                timestamp=datetime(2026, 11, 2, 11, 0, tzinfo=IST),
                speaker=Speaker.AGENT,
                text=(
                    "Your PAN ABCDE1234F, Aadhaar 2345 6789 0123, phone 9876543210, "
                    "account number 123456789012, email rahul.secret@example.com, OTP is 482910."
                ),
            ),
        ],
    )

    db_path = tmp_path / "pii_check.db"
    pq_path = tmp_path / "pii_check.parquet"
    html_path = tmp_path / "dashboard.html"

    store = AuditStore(db_path)
    try:
        pipeline = AuditPipeline(
            policy_set=policy_set,
            tier1=tier1_classifier,
            judge=LocalFallbackJudge(),
            store=store,
        )
        verdict = pipeline.evaluate_call(call)
        store.export_parquet(pq_path)
        rule_ids = [r.rule_id for r in policy_set.enabled_rules()]
        analytics = compute_full_analytics([verdict], rule_ids, wall_time_s=0.05)
        generate_dashboard_html([verdict], analytics, html_path)
    finally:
        store.close()

    verdict_json = verdict.model_dump_json()
    db_bytes = db_path.read_bytes().decode("utf-8", errors="ignore")
    pq_str = str(pq.read_table(pq_path).to_pydict())
    html_text = html_path.read_text(encoding="utf-8")

    for secret in RAW_SECRETS:
        assert secret not in verdict_json, f"Raw PII '{secret}' leaked into verdict JSON!"
        assert secret not in db_bytes, f"Raw PII '{secret}' leaked into SQLite!"
        assert secret not in pq_str, f"Raw PII '{secret}' leaked into Parquet!"
        assert secret not in html_text, f"Raw PII '{secret}' leaked into HTML dashboard!"
