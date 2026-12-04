# AI Assistance Audit Log

This log records AI tools used during construction of the Yubi Voice Agent Safety & Invariant Verification system, along with real technical issues, flawed assumptions, or subtle bugs caught and resolved during implementation and testing.

## Tools Utilized
- **Gemini (Antigravity coding assistant)**: Architecture scaffolding, module implementation, test generation, and verification.

## Incident Log
*(Entries added chronologically as bugs/flaws are encountered and diagnosed during development and testing.)*

### Entry 1: Remote Judge Verdict Parsing Defaulted Unknown Values to `PASS`
- **Where**: `src/judge/tier2.py` (`GeminiAPIJudge.evaluate`)
- **Flaw**: Initial draft mapped `verdict = VerdictStatus.FAIL if raw_v == "FAIL" else VerdictStatus.PASS`. If a remote LLM returned `"NEEDS_REVIEW"`, `"UNCERTAIN"`, or an unexpected string, it silently collapsed to `PASS`, violating the fail-closed safety invariant.
- **Fix**: Explicitly check `raw_v == "FAIL"` and `raw_v == "PASS"`, routing any other value to `VerdictStatus.NEEDS_REVIEW` with `fail_closed=True`.

### Entry 2: Post-Serialization PII Redaction Corrupted Numeric JSON Literals
- **Where**: `src/pipeline/store.py` (`AuditStore.upsert_idempotent`) and `src/report/dashboard.py`
- **Flaw**: Calling `redact_pii(verdict.model_dump_json())` on the serialized JSON string caused the 10-digit Indian phone regex (`[6-9]\d{9}`) to match floating-point decimals (e.g., `0.9876543210` -> `0.[REDACTED_PHONE]`), producing invalid JSON that crashed `AuditVerdict.model_validate_json` inside shard worker threads.
- **Diagnosis**: Caught by `test_idempotency_replay_yields_single_verdict_in_sqlite`, where a worker thread raised `ValidationError: Invalid JSON: invalid number` and `store.count()` fell short (24 vs 25). Also revealed that worker thread exceptions were not propagated in `AuditPipeline.process_batch`.
- **Fix**: Replaced string-level JSON redaction with recursive `_redact_nested()` over Python dicts/lists *before* JSON serialization (skipping `call_id` and `content_hash`), and surfaced worker exceptions in `process_batch()`.

### Entry 3: Floating-Point Underflow in Wilson CI and ASR Typo Sensitivity in Disclosure Regex
- **Where**: `src/stats/analytics.py` (`wilson_ci`) and `policies/rbi_fair_practices.yaml` (`ai_recording_disclosure`)
- **Flaw**: (1) At $k=0$, `center - half` yielded `3.47e-18 > 0.0` due to IEEE-754 rounding, failing `lo <= r`. (2) Strict `record(?:ed|ing)?` missed ASR corruptions (`recoreded`, `recoding`), dropping held-out precision on `ai_recording_disclosure` to 0.475.
- **Fix**: Clamped exact boundary endpoints ($k=0 \implies lo=0.0$, $k=n \implies hi=1.0$) and updated the YAML disclosure patterns (zero Python code change) to tolerate common ASR phonetic drops.
