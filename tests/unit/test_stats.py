"""Unit tests for statistical monitoring (Wilson CI, CUSUM, SPRT, Calibration)."""

from src.stats.analytics import calibration_metrics, cusum_drift, sprt_drift, wilson_ci


def test_wilson_ci_valid_bounds_including_extremes():
    for k, n in [(0, 100), (100, 100), (15, 200)]:
        r, lo, hi = wilson_ci(k, n)
        assert 0.0 <= lo <= r <= hi <= 1.0
    assert wilson_ci(0, 100)[2] > 0.0
    assert wilson_ci(100, 100)[1] < 1.0


def test_cusum_and_sprt_detect_rate_spike():
    nominal = [1 if i % 10 == 0 else 0 for i in range(80)]
    shifted = nominal + [1 if i % 2 == 0 else 0 for i in range(60)]

    c_nom = cusum_drift(nominal, baseline_p=0.10, target_p=0.30, threshold_h=4.5)
    c_shift = cusum_drift(shifted, baseline_p=0.10, target_p=0.30, threshold_h=4.5)
    assert not c_nom.alert
    assert c_shift.alert
    assert c_shift.trigger_index is not None and c_shift.trigger_index >= 80

    spike_window = [1 if i % 2 == 0 else 0 for i in range(60)]
    s_shift = sprt_drift(spike_window, p0=0.10, p1=0.30)
    assert s_shift.decision == "H1_DRIFT"


def test_calibration_metrics_perfect_vs_poor():
    y = [0, 0, 1, 1]
    perfect = calibration_metrics("perfect", y, [0.0, 0.0, 1.0, 1.0], n_bins=2)
    poor = calibration_metrics("poor", y, [0.9, 0.9, 0.1, 0.1], n_bins=2)
    assert perfect.ece == 0.0
    assert perfect.brier_score == 0.0
    assert poor.ece > 0.5
    assert poor.brier_score > 0.5
