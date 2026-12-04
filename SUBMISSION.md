**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Manasvi Khare
**Institution & Roll Identifier:** Vellore Institute of Technology, Bhopal | 23BCE10232
**GitHub Repository Link:** https://github.com/manasvikhare19/yubi-voice-audit
**Target Commit Hash:** c3224b32744a0937c1eb6c877c2a41c4fb8b2752

## 1. Problem Definition
Yubi operates autonomous voice agents for loan reminders and collections at ~100,000 calls/day (~1.16 calls/s 24h average; ~2.5 calls/s during the 11-hour calling window, plus intraday bursts). Sitting downstream of ASR/telephony over transcript and metadata streams, the auditor must enforce 8 RBI Fair Practices policies (`README.md`) deterministically while remaining resilient to paraphrases, Hinglish, ASR noise, and multi-turn split violations—without prohibitive LLM-on-everything latency or cost.

## 2. Solution Approach with Usecase
**Operator Workflow:**
1. Author or modify RBI rules declaratively in `policies/rbi_fair_practices.yaml` (no Python edits; compiled when the policy set is loaded).
2. Run `make run` (or stream `CallRecord`s through `AuditPipeline`), routing calls through the 3-tier cascade: Tier 0 FSM for deterministic/temporal rules, Tier 1 calibrated classifier for semantic threats/promises, and Tier 2 pluggable judge only on gray-zone calls (`0.15 <= p < 0.85`) or a `2%` QA sample.
3. Persist PII-redacted verdicts idempotently to SQLite/Parquet and track Wilson CIs plus CUSUM/SPRT drift alerts.
4. Open `outputs/dashboard.html` to inspect flagged calls, evidence, and stratified QA queues.

*Trade-off:* Cascading avoids LLM inference on ~74% of adversarial-heavy traffic (>90% nominal) while preserving recall on subtle Hinglish and paraphrases.

## 3. User Interface Design
`src/report/dashboard.py` generates an offline, PII-redacted HTML dashboard (`outputs/dashboard.html`) displaying KPI cards, per-rule violation rates with 95% Wilson CI bars, CUSUM/SPRT drift alerts with an SVG sparkline, classifier calibration metrics, and an interactive call drill-down inspector filtered by verdict, rule, adversarial variant, or QA stratum.

## 4. System Architecture & Technical Approach
- **Policy-as-Code (`src/policy/compiler.py`):** Compiles YAML rule definitions when loaded into executable checkers without modifying Python code.
- **Tier 0 FSM (`src/monitor/fsm.py`):** Performs $O(1)$ per-rule state advancement ($O(R)$ across $R$ rules) on in-order events, with `event_id`/`seq` deduplication, $O(\log k)$ min-heap reordering for $k$ out-of-order events, and a 2-turn `deque` window.
- **Tier 1 (`src/classifiers/tier1.py`):** Word `(1,2)` + char `char_wb (3,5)` TF-IDF + Platt-calibrated `LogisticRegression` (`cv=3`). Max-pooling across turns/windows guarantees monotonicity under benign tails.
- **Tier 2 & Pipeline (`src/judge/`, `src/pipeline/`, `src/stats/`):** `LocalFallbackJudge` (compositional offline) or `GeminiAPIJudge` (`--remote-judge`) fail closed to `NEEDS_REVIEW` on timeout; `crc32(call_id)` sharding, bounded backpressure queues, WAL SQLite + Parquet, recursive PII redaction, Wilson CIs, CUSUM/SPRT, and stratified QA sampling.

## 5. Invariants, Concurrency & Edge Conditions
Verified by 28 automated tests across `tests/{unit,invariants,metamorphic,adversarial}`:
- **Idempotency & Determinism:** Replaying calls yields one SQLite row (`PRIMARY KEY (call_id)` + `content_hash`) and identical verdicts.
- **Order/Duplicate Invariance:** Shuffled and duplicated `CallEvent`s yield identical Tier 0 and cascade verdicts.
- **Recall = 1.0 & Fail-Closed:** 100% recall on all 6 deterministic rules; Tier 2 timeouts/errors route strictly to `NEEDS_REVIEW`, never `PASS`.
- **Metamorphic, OOS & PII Safety:** Casing, ASR fillers, paraphrases, benign tails, and unseen OOS English/Hinglish phrasings preserve verdicts; zero raw PII persists in SQLite, Parquet, JSON, or HTML.

## 6. Empirical Benchmarks & Performance Metrics
*Synthetic Benchmark Scope & Environment:* Held-out generated data (not live production audio; `LocalFallbackJudge` offline mode, Python 3.12.0, Windows 11, 4 shards, `queue_capacity=32`), 1,000 calls (`seed=2026`, `456` violation / `544` clean, `45%` adversarial). Remote Gemini latency was not benchmarked at scale here.
- **Throughput & Latency:** **118.33 calls/s** (`8.45s` total), `p50 = 22.86 ms`, `p95 = 35.36 ms`, `p99 = 56.26 ms`.
- **Synthetic Accuracy & Confusion Counts:** Deterministic rules (`n_pos=46..65` each, `n_neg=935..954`): `FP=0, FN=0` (`P/R/F1=1.000`). Semantic rules: `no_threats_harassment` (`n_pos=64, n_neg=936` → `TP=59, FP=0, FN=5, TN=936`, `P=1.000, R=0.922, F1=0.959`); `no_unauthorized_promises` (`n_pos=58, n_neg=942` → `TP=57, FP=0, FN=1, TN=942`, `P=1.000, R=0.983, F1=0.991`).
- **Calibration:** `no_threats_harassment` `ECE=0.1141, Brier=0.0340`; `no_unauthorized_promises` `ECE=0.0819, Brier=0.0342`.
- **Cost & Drift:** Assuming `\$12.00/1k` remote LLM (`\$0.012/call`) and `\$0.04/1k` Tier 0/1 CPU, `25.9%` Tier 2 escalation yields **\$3.15/1k** (**73.8% savings**). Backpressure dropped `0` calls; CUSUM detected a 10%→33% shift at call 118 (offset 100).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Startup YAML compilation adds ~5ms load time for code-free rule edits; turn-window max-pooling enforces tail monotonicity rather than global call decay.
- **10× Bottleneck (1M calls/day ≈ 25–30 peak calls/s):** With remote LLM judges (~450ms latency, RPM limits), Tier 2 saturates first. *Remediation:* distill Tier 2 into a compact encoder to shrink the gray zone, micro-batch inference, and replace in-process queues with Kafka partitioned by `call_id` feeding autoscaled workers.

## 8. AI Assistance Audit Log (Mandatory)
**Tools:** Gemini (Antigravity coding assistant).
**Real Bugs Diagnosed & Fixed:**
1. *JSON Corruption via Post-Serialization PII Redaction:* `redact_pii()` on `verdict.model_dump_json()` matched 10-digit float decimals (`0.9876543210`) against the phone regex, producing invalid JSON (`0.[REDACTED_PHONE]`) and silent worker failures (`24/25` rows). *Fix:* Added pre-serialization recursive `_redact_nested()` and worker exception propagation.
2. *Fail-Closed Parsing & ASR Regex Drift:* `GeminiAPIJudge` defaulted non-`FAIL` strings to `PASS`, and strict disclosure regexes missed ASR typos (`recoreded`, precision `0.475`). *Fix:* Required explicit `"PASS"` else `NEEDS_REVIEW`, and updated YAML patterns with zero code changes.
