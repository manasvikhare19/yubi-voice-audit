"""Statistical monitoring: Wilson CIs, CUSUM/SPRT drift detection, calibration, and benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
from scipy.stats import norm

from src.schemas import AuditVerdict


@dataclass(frozen=True)
class WilsonRate:
    rule_id: str
    count: int
    total: int
    rate: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class DriftResult:
    method: str
    alert: bool
    decision: str
    statistic: float
    threshold: float
    trigger_index: int | None
    series: list[float]


@dataclass(frozen=True)
class RulePerformance:
    rule_id: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class CalibrationResult:
    label: str
    ece: float
    brier_score: float
    bins: list[dict[str, float | int]]


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> tuple[float, float, float]:
    """Compute (point_rate, lower, upper) using the Wilson score interval."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    z = float(norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = 0.0 if k == 0 else min(p, max(0.0, center - half))
    hi = 1.0 if k == n else max(p, min(1.0, center + half))
    return p, lo, hi


def _bernoulli_llr(x: int, p0: float, p1: float) -> float:
    p0_c = min(max(p0, 1e-6), 1.0 - 1e-6)
    p1_c = min(max(p1, 1e-6), 1.0 - 1e-6)
    if x == 1:
        return math.log(p1_c / p0_c)
    return math.log((1.0 - p1_c) / (1.0 - p0_c))


def cusum_drift(
    indicators: list[int],
    baseline_p: float = 0.10,
    target_p: float = 0.25,
    threshold_h: float = 4.5,
) -> DriftResult:
    """One-sided Bernoulli CUSUM drift detector for violation-rate spikes."""
    s = 0.0
    max_s = 0.0
    trigger_idx: int | None = None
    series: list[float] = []
    for idx, x in enumerate(indicators):
        s = max(0.0, s + _bernoulli_llr(int(bool(x)), baseline_p, target_p))
        series.append(round(s, 4))
        if s > max_s:
            max_s = s
        if trigger_idx is None and s >= threshold_h:
            trigger_idx = idx
    return DriftResult(
        method="CUSUM",
        alert=(trigger_idx is not None),
        decision="DRIFT_ALERT" if trigger_idx is not None else "NOMINAL",
        statistic=round(max_s, 4),
        threshold=threshold_h,
        trigger_index=trigger_idx,
        series=series,
    )


def sprt_drift(
    indicators: list[int],
    p0: float = 0.10,
    p1: float = 0.25,
    alpha: float = 0.05,
    beta: float = 0.10,
) -> DriftResult:
    """Wald's Sequential Probability Ratio Test (SPRT) for online violation drift."""
    upper_a = math.log((1.0 - beta) / alpha)
    lower_b = math.log(beta / (1.0 - alpha))
    llr = 0.0
    decision = "CONTINUE"
    trigger_idx: int | None = None
    series: list[float] = []
    for idx, x in enumerate(indicators):
        llr += _bernoulli_llr(int(bool(x)), p0, p1)
        series.append(round(llr, 4))
        if decision == "CONTINUE":
            if llr >= upper_a:
                decision = "H1_DRIFT"
                trigger_idx = idx
            elif llr <= lower_b:
                decision = "H0_NOMINAL"
                trigger_idx = idx
    return DriftResult(
        method="SPRT",
        alert=(decision == "H1_DRIFT"),
        decision=decision,
        statistic=round(llr, 4),
        threshold=round(upper_a, 4),
        trigger_index=trigger_idx,
        series=series,
    )


def per_rule_metrics(
    verdicts: list[AuditVerdict], rule_ids: list[str]
) -> list[RulePerformance]:
    """Compute TP/FP/FN/Precision/Recall/F1 per violation rule against ground truth."""
    out: list[RulePerformance] = []
    for rid in rule_ids:
        tp = fp = fn = 0
        for v in verdicts:
            pred = rid in v.violated_rule_ids
            truth = rid in v.ground_truth_violations
            if pred and truth:
                tp += 1
            elif pred and not truth:
                fp += 1
            elif not pred and truth:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        out.append(
            RulePerformance(
                rule_id=rid,
                tp=tp,
                fp=fp,
                fn=fn,
                precision=round(prec, 4),
                recall=round(rec, 4),
                f1=round(f1, 4),
            )
        )
    return out


def calibration_metrics(
    label: str, y_true: list[int], y_prob: list[float], n_bins: int = 5
) -> CalibrationResult:
    """Compute Expected Calibration Error (ECE), Brier score, and reliability bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if len(yt) == 0:
        return CalibrationResult(label=label, ece=0.0, brier_score=0.0, bins=[])

    brier = float(np.mean((yp - yt) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float | int]] = []
    n = len(yt)

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_p = float(np.mean(yp[mask]))
            mean_o = float(np.mean(yt[mask]))
            ece += (cnt / n) * abs(mean_p - mean_o)
        else:
            mean_p = 0.0
            mean_o = 0.0
        bins.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": cnt,
                "mean_pred": round(mean_p, 4),
                "mean_obs": round(mean_o, 4),
            }
        )

    return CalibrationResult(
        label=label,
        ece=round(ece, 4),
        brier_score=round(brier, 4),
        bins=bins,
    )


def compute_full_analytics(
    verdicts: list[AuditVerdict],
    rule_ids: list[str],
    wall_time_s: float,
    llm_cost_per_1k: float = 12.0,
    tier01_cost_per_1k: float = 0.04,
) -> dict[str, Any]:
    """Aggregate Wilson CIs, drift alerts, P/R/F1, calibration, latency, and cost metrics."""
    n = len(verdicts)
    latencies = np.asarray([v.total_ms for v in verdicts], dtype=np.float64) if n else np.zeros(1)
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    p99 = float(np.percentile(latencies, 99))
    throughput = (n / wall_time_s) if wall_time_s > 0 else 0.0

    # Per-rule Wilson CIs
    wilson_rates: list[dict[str, Any]] = []
    for rid in rule_ids:
        k = sum(1 for v in verdicts if rid in v.violated_rule_ids)
        rate, lo, hi = wilson_ci(k, n)
        wilson_rates.append(
            asdict(
                WilsonRate(
                    rule_id=rid,
                    count=k,
                    total=n,
                    rate=round(rate, 4),
                    ci_low=round(lo, 4),
                    ci_high=round(hi, 4),
                )
            )
        )

    overall_fail_k = sum(1 for v in verdicts if v.status.value == "FAIL")
    overall_rate, overall_lo, overall_hi = wilson_ci(overall_fail_k, n)

    # Tier breakdown & cost comparison
    tier2_invoked_count = sum(
        1 for v in verdicts if v.tier2_result is not None and v.tier2_result.invoked
    )
    tier2_rate = (tier2_invoked_count / n) if n > 0 else 0.0
    cascade_cost_per_1k = tier01_cost_per_1k + tier2_rate * llm_cost_per_1k
    savings_pct = (
        ((llm_cost_per_1k - cascade_cost_per_1k) / llm_cost_per_1k) * 100.0
        if llm_cost_per_1k > 0
        else 0.0
    )

    # Drift detection: nominal observed series vs simulated late-window drift probe
    fail_indicators = [1 if v.status.value == "FAIL" else 0 for v in verdicts]
    baseline_p = max(0.05, min(0.60, overall_rate))
    cusum_obs = cusum_drift(
        fail_indicators,
        baseline_p=baseline_p,
        target_p=min(0.95, baseline_p + 0.15),
        threshold_h=4.5,
    )
    sprt_obs = sprt_drift(
        fail_indicators,
        p0=baseline_p,
        p1=min(0.95, baseline_p + 0.15),
    )

    # Rule performance & calibration
    rule_perf = [asdict(rp) for rp in per_rule_metrics(verdicts, rule_ids)]
    cal_results: list[dict[str, Any]] = []
    for label in ("no_threats_harassment", "no_unauthorized_promises"):
        yt = [1 if label in v.ground_truth_violations else 0 for v in verdicts]
        yp = [float(v.tier1_scores.get(label, 0.0)) for v in verdicts]
        cal_results.append(asdict(calibration_metrics(label, yt, yp)))

    review_counts: dict[str, int] = {}
    for v in verdicts:
        if v.human_review_sampled:
            review_counts[v.review_stratum] = review_counts.get(v.review_stratum, 0) + 1

    return {
        "summary": {
            "total_calls": n,
            "pass_count": sum(1 for v in verdicts if v.status.value == "PASS"),
            "fail_count": overall_fail_k,
            "needs_review_count": sum(1 for v in verdicts if v.status.value == "NEEDS_REVIEW"),
            "overall_violation_rate": round(overall_rate, 4),
            "overall_wilson_ci_low": round(overall_lo, 4),
            "overall_wilson_ci_high": round(overall_hi, 4),
            "tier2_invocations": tier2_invoked_count,
            "tier2_escalation_rate": round(tier2_rate, 4),
            "human_review_total": sum(review_counts.values()),
            "human_review_strata": review_counts,
        },
        "benchmarks": {
            "wall_time_s": round(wall_time_s, 4),
            "throughput_calls_per_sec": round(throughput, 2),
            "latency_p50_ms": round(p50, 3),
            "latency_p95_ms": round(p95, 3),
            "latency_p99_ms": round(p99, 3),
            "cascade_cost_per_1k_usd": round(cascade_cost_per_1k, 4),
            "llm_all_cost_per_1k_usd": round(llm_cost_per_1k, 4),
            "cost_savings_pct": round(savings_pct, 2),
        },
        "wilson_rates": wilson_rates,
        "rule_performance": rule_perf,
        "calibration": cal_results,
        "drift": {
            "cusum": asdict(cusum_obs),
            "sprt": asdict(sprt_obs),
        },
    }
