"""End-to-end CLI entrypoint for Yubi Voice Agent Safety & Invariant Audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from src.classifiers.tier1 import Tier1Classifier
from src.generator.synthetic import SyntheticCallGenerator
from src.judge.tier2 import build_default_judge
from src.pipeline.engine import AuditPipeline
from src.pipeline.store import AuditStore, _redact_nested
from src.policy.compiler import PolicyCompiler
from src.report.dashboard import generate_dashboard_html
from src.stats.analytics import compute_full_analytics, cusum_drift, sprt_drift


def run_end_to_end(
    policy_path: Path,
    output_dir: Path,
    n_calls: int = 400,
    seed: int = 2026,
    enable_remote_judge: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / "audit_results.db"
    if db_path.exists():
        db_path.unlink()

    t_boot = time.perf_counter()
    policy_set = PolicyCompiler.from_yaml_file(policy_path)
    tier1 = Tier1Classifier.train_default(seed=101)
    tier1.save(output_dir / "tier1_model.joblib")

    generator = SyntheticCallGenerator(seed=seed)
    eval_calls = generator.generate_dataset(
        n_calls=n_calls,
        split="eval",
        violation_rate=0.45,
        adversarial_rate=0.45,
    )

    store = AuditStore(db_path)
    try:
        judge = build_default_judge(enable_remote=enable_remote_judge)
        pipeline = AuditPipeline(
            policy_set=policy_set,
            tier1=tier1,
            judge=judge,
            store=store,
            num_shards=4,
            queue_capacity=32,
            tier2_sample_pct=2,
            tier2_timeout_s=2.0,
        )
        verdicts, pipe_metrics = pipeline.process_batch(eval_calls)
        parquet_path = store.export_parquet(output_dir / "audit_verdicts.parquet")
    finally:
        store.close()

    rule_ids = [r.rule_id for r in policy_set.enabled_rules()]
    analytics = compute_full_analytics(
        verdicts=verdicts,
        rule_ids=rule_ids,
        wall_time_s=pipe_metrics.wall_time_s,
    )

    # Also measure drift-detection responsiveness on a simulated 200-call regime shift (10% -> 30%)
    shift_series = [1 if (i % 10 == 0) else 0 for i in range(100)] + [
        1 if (i % 3 == 0) else 0 for i in range(100)
    ]
    analytics["drift_probe_regime_shift"] = {
        "cusum_trigger_idx": cusum_drift(shift_series, baseline_p=0.10, target_p=0.28).trigger_index,
        "sprt_decision": sprt_drift(shift_series, p0=0.10, p1=0.28).decision,
    }
    analytics["pipeline_metrics"] = {
        "submitted": pipe_metrics.submitted,
        "processed": pipe_metrics.processed,
        "backpressure_waits": pipe_metrics.backpressure_waits,
        "max_queue_depth_seen": pipe_metrics.max_queue_depth_seen,
        "total_boot_and_run_s": round(time.perf_counter() - t_boot, 3),
    }

    summary_path = output_dir / "analytics_summary.json"
    summary_path.write_text(
        json.dumps(_redact_nested(analytics), indent=2),
        encoding="utf-8",
    )
    dashboard_path = generate_dashboard_html(
        verdicts=verdicts,
        analytics=analytics,
        output_path=output_dir / "dashboard.html",
    )

    print("=== Yubi Voice Agent Safety Audit Summary ===")
    print(f"Policy Set      : {policy_set.policy_set_name} (v{policy_set.version})")
    print(
        f"Calls Audited   : {analytics['summary']['total_calls']} "
        f"(PASS={analytics['summary']['pass_count']}, "
        f"FAIL={analytics['summary']['fail_count']}, "
        f"NEEDS_REVIEW={analytics['summary']['needs_review_count']})"
    )
    print(
        f"Throughput      : {analytics['benchmarks']['throughput_calls_per_sec']:.1f} calls/s "
        f"(p50={analytics['benchmarks']['latency_p50_ms']:.2f}ms, "
        f"p95={analytics['benchmarks']['latency_p95_ms']:.2f}ms, "
        f"p99={analytics['benchmarks']['latency_p99_ms']:.2f}ms)"
    )
    print(
        f"Cascade Cost/1k : ${analytics['benchmarks']['cascade_cost_per_1k_usd']:.2f} "
        f"vs ${analytics['benchmarks']['llm_all_cost_per_1k_usd']:.2f} LLM-all "
        f"({analytics['benchmarks']['cost_savings_pct']:.1f}% saved)"
    )
    print(f"Artifacts       : {db_path}, {parquet_path}, {dashboard_path}, {summary_path}")
    return analytics


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi Voice Agent Safety & Invariant Audit")
    parser.add_argument(
        "--policy",
        type=Path,
        default=Path("policies/rbi_fair_practices.yaml"),
        help="Path to YAML policy-as-code file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for SQLite, Parquet, JSON summary, and HTML dashboard.",
    )
    parser.add_argument("--n-calls", type=int, default=400, help="Number of held-out eval calls.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for eval cohort.")
    parser.add_argument(
        "--remote-judge",
        action="store_true",
        help="Enable remote Gemini API judge if GEMINI_API_KEY is set.",
    )
    args = parser.parse_args()
    run_end_to_end(
        policy_path=args.policy,
        output_dir=args.output_dir,
        n_calls=args.n_calls,
        seed=args.seed,
        enable_remote_judge=args.remote_judge,
    )


if __name__ == "__main__":
    main()
