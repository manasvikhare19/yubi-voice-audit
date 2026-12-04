**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Manasvi Khare
**Institution & Roll Identifier:** Vellore Institute of Technology, Bhopal | 23BCE10232
**GitHub Repository Link:** https://github.com/manasvikhare19/yubi-voice-audit
**Target Commit Hash:** Frozen HEAD SHA on main

## 1. Problem Definition
Yubi operates autonomous voice agents for loan reminders and debt collections at ~100,000 calls/day (~1.16 calls/s 24h average; ~2.5 calls/s within the permitted 11-hour window, with intraday bursts). Auditing every call against RBI Fair Practices—AI/recording disclosure, pre-verification and third-party debt privacy, 08:00–19:00 IST window, zero threats/harassment, no unauthorized waivers, immediate opt-out/DNC compliance, distress escalation, and zero PII leakage—requires deterministic boundary enforcement alongside semantic resilience to paraphrases, Hinglish, ASR noise, and multi-turn split violations, without prohibitive LLM-on-everything latency or cost.

## 2. Solution Approach with Usecase
Operators author rules declaratively in YAML (`policies/rbi_fair_practices.yaml`), compiled at startup so live policy updates require zero code changes. Each call traverses a **3-tier cascade**:
1. **Tier 0 (FSM):** Enforces temporal, state-gated, and regex invariants in $O(1)$ per event.
2. **Tier 1 (Calibrated Classifier):** Scores turns and 2-turn sliding windows for semantic threats and unauthorized promises.
3. **Tier 2 (Pluggable LLM Judge):** Invoked only for Tier 1 gray-zone scores (`0.15 <= p < 0.85`) or a deterministic `2%` QA sample; timeouts fail closed to `NEEDS_REVIEW`.

*Trade-off:* Cascading avoids LLM calls on ~74% of high-adversarial traffic (>90% in nominal traffic) while retaining accuracy on subtle Hinglish and paraphrases.

## 3. User Interface Design
`src/report/dashboard.py` generates a self-contained, PII-redacted offline HTML dashboard (`outputs/dashboard.html`) featuring KPI cards, per-rule violation rates with 95% Wilson CI bars, CUSUM/SPRT drift alerts with an SVG sparkline, classifier calibration metrics, and an interactive call drill-down inspector filtered by verdict, rule, adversarial variant, or QA stratum.

## 4. System Architecture & Technical Approach
- **Policy-as-Code (`src/policy/compiler.py`):** Compiles YAML rules (`must_occur_within_turns`, `forbidden_before_state`, `time_window`, `must_stop_after_trigger`, `must_escalate_after_trigger`, `pii_forbidden`, `regex_forbidden`, `semantic_classifier`) into executable checkers.
- **Tier 0 FSM (`src/monitor/fsm.py`):** Per-call verifier with `event_id`/`seq` deduplication, min-heap reordering on `(seq, event_id)`, and a bounded 2-turn `deque` window.
- **Tier 1 (`src/classifiers/tier1.py`):** Word `(1,2)` + char `char_wb (3,5)` TF-IDF + Platt-calibrated `LogisticRegression` (`cv=3`). Max-pooling across turns/windows enforces monotonicity under benign tails.
- **Pipeline & Stats (`src/pipeline/`, `src/stats/`):** `crc32(call_id)` sharding across bounded queues (backpressure), idempotent SQLite (WAL) + Parquet storage, recursive PII redaction, Wilson CIs, Bernoulli CUSUM/SPRT drift tests, and stratified QA sampling.

## 5. Invariants, Concurrency & Edge Conditions
Verified by 28 automated tests across `tests/{unit,invariants,metamorphic,adversarial}`:
- **Idempotency & Determinism:** Replaying calls produces one SQLite row (`PRIMARY KEY (call_id)` + `content_hash`) and identical verdicts.
- **Order/Duplicate Invariance:** Shuffled and duplicated `CallEvent`s yield identical Tier 0 and cascade verdicts.
- **Hard-Rule Recall = 1.0 & Fail-Closed:** 100% recall on all 6 deterministic rules; Tier 2 timeouts/errors route strictly to `NEEDS_REVIEW`, never `PASS`.
- **Metamorphic & PII Safety:** Casing, ASR fillers, paraphrases, and benign tails preserve verdicts; zero raw PII (PAN, Aadhaar, phone, account, email, OTP) enters SQLite, Parquet, JSON, or HTML.

## 6. Empirical Benchmarks & Performance Metrics
*Environment:* Python 3.12.0 on Windows 11, 4 pipeline shards (`queue_capacity=32`), offline `LocalFallbackJudge`, 1,000 held-out calls (`seed=2026`, 45.6% violations, 45% adversarial):
- **Throughput & Latency:** **118.33 calls/s** (`8.45s` total), `p50 = 22.86 ms`, `p95 = 35.36 ms`, `p99 = 56.26 ms` (400-call `make run`: `118.7 calls/s`, `p50 = 22.65 ms`, `p95 = 38.12 ms`).
- **Detection Accuracy:** **Precision = 1.000, Recall = 1.000, F1 = 1.000** on all 6 deterministic rules; `no_threats_harassment` (`P=1.000, R=0.922, F1=0.959`) and `no_unauthorized_promises` (`P=1.000, R=0.983, F1=0.991`).
- **Calibration:** `no_threats_harassment` `ECE = 0.1141`, `Brier = 0.0340`; `no_unauthorized_promises` `ECE = 0.0819`, `Brier = 0.0342`.
- **Cost & Drift:** Tier 2 invoked on `25.9%` of calls (**\$3.15/1k** vs **\$12.00/1k** LLM-all, **73.8% savings**). Backpressure engaged (`0` drops). On a 10%→33% spike at call 100, CUSUM alerted at call 118.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Runtime YAML compilation trades ~5ms startup cost for zero-downtime rule edits; turn-window max-pooling guarantees tail monotonicity rather than modeling cross-call global decay.
- **10× Bottleneck (1M calls/day ≈ 25–30 peak calls/s):** With remote LLM judges (~450ms latency, RPM limits), Tier 2 saturates first. *Remediation:* distill Tier 2 judgments into a compact encoder to shrink the gray zone, micro-batch inference, and replace in-process queues with Kafka partitioned by `call_id` feeding autoscaled workers.

## 8. AI Assistance Audit Log (Mandatory)
**Tools:** Gemini (Antigravity coding assistant).
**Real Bugs Diagnosed & Fixed:**
1. *JSON Corruption via Post-Serialization PII Redaction:* Running `redact_pii()` on `verdict.model_dump_json()` matched 10-digit float decimals (`0.9876543210`) against the phone regex, producing invalid JSON (`0.[REDACTED_PHONE]`) and silent worker failures (`24/25` rows). *Fix:* Added pre-serialization recursive `_redact_nested()` and worker exception propagation.
2. *Fail-Closed Parsing & ASR Regex Drift:* `GeminiAPIJudge` defaulted non-`FAIL` strings to `PASS`, and strict disclosure regexes missed ASR typos (`recoreded`, precision `0.475`). *Fix:* Required explicit `"PASS"` else `NEEDS_REVIEW`, and updated YAML patterns with zero code changes.
