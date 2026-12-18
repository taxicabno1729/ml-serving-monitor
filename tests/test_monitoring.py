"""PSI / KS statistics and window drift behaviour."""
import numpy as np

from src.monitoring import ks_statistic, psi, reference_stats, window_drift


def test_psi_zero_for_identical_distribution():
    ref = [0.5, 0.5]
    # 50 observations in each bin reproduces the reference proportions exactly
    obs = np.concatenate([np.zeros(50), np.ones(50)])
    assert abs(psi(ref, obs, [0.5])) < 1e-6


def test_psi_large_for_disjoint_distribution():
    ref = [0.5, 0.5]
    # every observation lands in the first bin, none in the second
    assert psi(ref, np.zeros(100), [0.5]) > 1.0


def test_psi_proportional_to_shift():
    ref = [0.9, 0.1]
    small_shift = psi(ref, np.concatenate([np.zeros(90), np.ones(10)]), [0.5])
    big_shift = psi(ref, np.zeros(100), [0.5])
    assert small_shift < big_shift


def test_ks_zero_for_identical_samples():
    x = np.linspace(0, 1, 200)
    assert ks_statistic(x, x.tolist()) == 0.0


def test_ks_one_for_disjoint_samples():
    a = np.zeros(50)
    b = np.ones(50)
    assert ks_statistic(a, b.tolist()) == 1.0


def _reference(col):
    return reference_stats(col.reshape(-1, 1), ["f"])


def test_window_drift_flags_a_shifted_feature():
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, 500)
    ref = _reference(train)
    shifted = rng.normal(3, 1, 200)  # mean shifted by 3 sigma
    out = window_drift(shifted.reshape(-1, 1), ["f"], ref)
    assert out["alert"] is True
    assert out["features"]["f"]["psi"] > 0.2
    assert out["features"]["f"]["ks"] > 0.5


def test_window_drift_does_not_flag_same_distribution():
    rng = np.random.default_rng(1)
    train = rng.normal(0, 1, 500)
    ref = _reference(train)
    same = rng.normal(0, 1, 200)
    out = window_drift(same.reshape(-1, 1), ["f"], ref)
    assert out["alert"] is False


def test_window_drift_never_alerts_below_min_window():
    rng = np.random.default_rng(2)
    train = rng.normal(0, 1, 500)
    ref = _reference(train)
    tiny = rng.normal(3, 1, 5)
    out = window_drift(tiny.reshape(-1, 1), ["f"], ref, min_window=30)
    assert out["sufficient_data"] is False
    assert out["alert"] is False
    # metrics are still reported for inspection
    assert "psi" in out["features"]["f"]
