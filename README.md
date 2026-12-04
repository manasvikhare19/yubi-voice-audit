# Yubi AI Voice Agent Safety & Invariant Verification

Continuous compliance and safety auditing framework for autonomous voice agents conducting loan reminders and debt collections under an **RBI Fair Practices-style Policy-as-Code** specification. Operates downstream of the voice/ASR pipeline over structured transcript and interaction-metadata event streams.

## One-Command Execution

Runs all 28 automated tests (unit, invariants, metamorphic, adversarial), trains the calibrated Tier 1 semantic classifiers, audits a held-out synthetic adversarial cohort across a sharded 3-tier cascade, persists idempotent results to SQLite & Parquet, computes statistical monitoring metrics, and generates an offline interactive HTML dashboard—all in under 30 seconds without external API keys.

```bash
make run
```

Or via Docker (mounting `outputs/` so the generated dashboard remains accessible on the host):

```bash
docker build -t yubi-voice-audit .
docker run --rm -v "$(pwd)/outputs:/app/outputs" yubi-voice-audit
```

To inspect the generated dashboard, open `outputs/dashboard.html` in any browser.

## Architectural Execution Flow

1. **Policy-as-Code ([policies/rbi_fair_practices.yaml](policies/rbi_fair_practices.yaml) → [src/policy/compiler.py](src/policy/compiler.py))**: Compiles declarative YAML rules (time windows, turn-bounded disclosures, state-gated privacy, DNC/distress triggers, PII regexes, and semantic thresholds) when the policy set is loaded, so new or modified rules require zero Python code changes.
2. **Tier 0 — Deterministic Runtime FSM ([src/monitor/fsm.py](src/monitor/fsm.py))**: Deterministic per-call state machine performing $O(1)$ per-rule state advancement ($O(R)$ across $R$ compiled rules) on in-order events, $O(\log k)$ min-heap reordering for $k$ out-of-order buffered events (`event_id`/`seq` deduplication), and a 2-turn sliding window for split-turn detection.
3. **Tier 1 — Lightweight Calibrated Classifiers ([src/classifiers/tier1.py](src/classifiers/tier1.py))**: Word `(1,2)` + char `char_wb (3,5)` TF-IDF + sigmoid-calibrated `LogisticRegression` scoring each turn and 2-turn window with max-pooling (guarantees monotonicity when benign turns are appended).
4. **Tier 2 — Pluggable LLM Judge ([src/judge/tier2.py](src/judge/tier2.py))**: Invoked only for Tier 1 gray-zone scores (`[0.15, 0.85)`) or deterministic `2%` QA audit samples. Ships with an offline `LocalFallbackJudge` and an optional `GeminiAPIJudge` (`GEMINI_API_KEY` + `--remote-judge`). Any timeout or error **fails closed** to `NEEDS_REVIEW`.
5. **Sharded Idempotent Pipeline & Storage ([src/pipeline/engine.py](src/pipeline/engine.py), [src/pipeline/store.py](src/pipeline/store.py))**: Shards deterministically by `crc32(call_id) % num_shards` across bounded backpressure queues, persists idempotently to SQLite (WAL) and Parquet, and redacts raw PII recursively before persistence.
6. **Statistical Monitor & Report UI ([src/stats/analytics.py](src/stats/analytics.py), [src/report/dashboard.py](src/report/dashboard.py))**: Computes 95% Wilson CIs, CUSUM & SPRT drift detection, stratified human-review sampling, ECE/Brier calibration, and renders `outputs/dashboard.html`.

## Repository Layout

```
├── policies/rbi_fair_practices.yaml   # Declarative RBI Fair Practices policy rules
├── src/
│   ├── policy/                        # YAML compiler & PII detector/redactor
│   ├── generator/                     # Synthetic & adversarial call generator
│   ├── monitor/                       # Tier 0 O(1) deterministic FSM
│   ├── classifiers/                   # Tier 1 TF-IDF + calibrated LogisticRegression
│   ├── judge/                         # Tier 2 pluggable LLM judge (offline fallback + fail-closed)
│   ├── pipeline/                      # Sharded backpressure workers, SQLite & Parquet store
│   ├── stats/                         # Wilson CIs, CUSUM/SPRT, calibration, benchmarks
│   ├── report/                        # Self-contained offline HTML dashboard
│   └── cli.py                         # End-to-end CLI entrypoint
├── tests/
│   ├── unit/                          # Compiler, PII, FSM, Tier 1, Tier 2, stats tests
│   ├── invariants/                    # Idempotency, determinism, OOO/dup, recall=1, fail-closed, no-PII
│   ├── metamorphic/                   # Casing, ASR noise, paraphrase, benign-tail monotonicity
│   └── adversarial/                   # Held-out adversarial cohort & split-turn tests
├── Dockerfile
├── Makefile
├── requirements.txt                   # Strictly pinned dependencies
├── pyproject.toml
├── SUBMISSION.md                      # Concise technical engineering report (<=800 words)
└── AI_AUDIT_LOG.md                    # Chronological log of AI bugs diagnosed and fixed
```

## Useful Commands

```bash
make install   # Install pinned dependencies
make test      # Run full pytest suite (28 tests across unit/invariants/metamorphic/adversarial)
make run       # Run tests + 400-call end-to-end audit & generate outputs/dashboard.html
python -m src.cli --n-calls 1000 --output-dir outputs   # Run 1,000-call benchmark
```
