"""Idempotent SQLite (WAL) + Parquet persistence layer with mandatory PII redaction."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from src.policy.pii import redact_pii
from src.schemas import AuditVerdict


def _redact_nested(obj: Any, skip_keys: frozenset[str] = frozenset({"call_id", "content_hash"})) -> Any:
    """Recursively redact raw PII only inside string values, preserving numeric/JSON structure."""
    if isinstance(obj, str):
        return redact_pii(obj)
    if isinstance(obj, list):
        return [_redact_nested(x, skip_keys) for x in obj]
    if isinstance(obj, dict):
        return {
            k: (v if k in skip_keys else _redact_nested(v, skip_keys))
            for k, v in obj.items()
        }
    return obj


class AuditStore:
    """Thread-safe, idempotent verdict store backed by SQLite (WAL) and Parquet export."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_verdicts (
                    call_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    highest_tier_used TEXT NOT NULL,
                    violated_rule_ids_json TEXT NOT NULL,
                    fail_closed INTEGER NOT NULL,
                    human_review_sampled INTEGER NOT NULL,
                    review_stratum TEXT NOT NULL,
                    total_ms REAL NOT NULL,
                    adversarial_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                """
            )
            self._conn.commit()

    def get_by_call_id(self, call_id: str) -> AuditVerdict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM audit_verdicts WHERE call_id = ?",
                (call_id,),
            ).fetchone()
        if not row:
            return None
        return AuditVerdict.model_validate_json(row[0])

    def upsert_idempotent(self, verdict: AuditVerdict) -> tuple[AuditVerdict, bool]:
        """Insert verdict idempotently by call_id and content_hash.

        Returns (stored_verdict, inserted_or_updated_bool).
        """
        # Defense-in-depth: redact only string values before JSON serialization
        safe_dict = _redact_nested(verdict.model_dump(mode="json"))
        safe_verdict = AuditVerdict.model_validate(safe_dict)
        safe_payload = safe_verdict.model_dump_json()

        with self._lock:
            existing = self._conn.execute(
                "SELECT content_hash, payload_json FROM audit_verdicts WHERE call_id = ?",
                (safe_verdict.call_id,),
            ).fetchone()
            if existing and existing[0] == safe_verdict.content_hash:
                return AuditVerdict.model_validate_json(existing[1]), False

            self._conn.execute(
                """
                INSERT INTO audit_verdicts (
                    call_id, content_hash, status, highest_tier_used,
                    violated_rule_ids_json, fail_closed, human_review_sampled,
                    review_stratum, total_ms, adversarial_type, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(call_id) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    status = excluded.status,
                    highest_tier_used = excluded.highest_tier_used,
                    violated_rule_ids_json = excluded.violated_rule_ids_json,
                    fail_closed = excluded.fail_closed,
                    human_review_sampled = excluded.human_review_sampled,
                    review_stratum = excluded.review_stratum,
                    total_ms = excluded.total_ms,
                    adversarial_type = excluded.adversarial_type,
                    payload_json = excluded.payload_json,
                    updated_at = datetime('now');
                """,
                (
                    safe_verdict.call_id,
                    safe_verdict.content_hash,
                    safe_verdict.status.value,
                    safe_verdict.highest_tier_used,
                    json.dumps(safe_verdict.violated_rule_ids),
                    1 if safe_verdict.fail_closed else 0,
                    1 if safe_verdict.human_review_sampled else 0,
                    safe_verdict.review_stratum,
                    float(safe_verdict.total_ms),
                    safe_verdict.adversarial_type,
                    safe_payload,
                ),
            )
            self._conn.commit()
        return safe_verdict, True

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM audit_verdicts").fetchone()
        return int(row[0]) if row else 0

    def load_all(self) -> list[AuditVerdict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM audit_verdicts ORDER BY call_id ASC"
            ).fetchall()
        return [AuditVerdict.model_validate_json(r[0]) for r in rows]

    def export_parquet(self, parquet_path: str | Path) -> Path:
        """Export flattened, PII-redacted verdicts to Apache Parquet."""
        verdicts = self.load_all()
        out_path = Path(parquet_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        rows: list[dict[str, Any]] = []
        for v in verdicts:
            rows.append(
                {
                    "call_id": v.call_id,
                    "content_hash": v.content_hash,
                    "status": v.status.value,
                    "violated_rule_ids": ",".join(v.violated_rule_ids),
                    "num_violations": len(v.violated_rule_ids),
                    "highest_tier_used": v.highest_tier_used,
                    "tier0_ms": v.tier0_ms,
                    "tier1_ms": v.tier1_ms,
                    "tier2_ms": v.tier2_ms,
                    "total_ms": v.total_ms,
                    "fail_closed": v.fail_closed,
                    "human_review_sampled": v.human_review_sampled,
                    "review_stratum": v.review_stratum,
                    "adversarial_type": v.adversarial_type,
                    "ground_truth_violations": ",".join(v.ground_truth_violations),
                }
            )

        schema = pa.schema(
            [
                ("call_id", pa.string()),
                ("content_hash", pa.string()),
                ("status", pa.string()),
                ("violated_rule_ids", pa.string()),
                ("num_violations", pa.int32()),
                ("highest_tier_used", pa.string()),
                ("tier0_ms", pa.float64()),
                ("tier1_ms", pa.float64()),
                ("tier2_ms", pa.float64()),
                ("total_ms", pa.float64()),
                ("fail_closed", pa.bool_()),
                ("human_review_sampled", pa.bool_()),
                ("review_stratum", pa.string()),
                ("adversarial_type", pa.string()),
                ("ground_truth_violations", pa.string()),
            ]
        )
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(table, out_path)
        return out_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()
