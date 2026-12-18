"""Drift monitoring: population stability index (PSI) and KS per feature.

Reference stats are captured on the training design matrix and stored in the
model artifact. Incoming windows are compared against them.
"""
from __future__ import annotations

import numpy as np

PSI_ALERT = 0.2  # common rule of thumb: >0.2 is a significant shift
EPS = 1e-6


def _bin_edges(col: np.ndarray) -> list[float]:
    """Decile edges for continuous columns, 0.5 split for binary columns."""
    if len(np.unique(col)) <= 2:
        return [0.5]
    edges = np.quantile(col, np.linspace(0.1, 0.9, 9)).tolist()
    # drop duplicate edges (heavily tied columns)
    out: list[float] = []
    for e in edges:
        if not out or e > out[-1]:
            out.append(float(e))
    return out or [0.5]


def reference_stats(design: np.ndarray, feature_names: list[str]) -> dict:
    """Per-feature edges, reference bin proportions and a quantile grid for KS."""
    stats = {}
    for j, name in enumerate(feature_names):
        col = design[:, j]
        edges = _bin_edges(col)
        bins = np.digitize(col, edges)
        props = np.bincount(bins, minlength=len(edges) + 1) / len(col)
        quantiles = np.quantile(col, np.linspace(0.0, 1.0, 101)).tolist()
        stats[name] = {
            "edges": edges,
            "props": props.tolist(),
            "quantiles": quantiles,
        }
    return stats


def psi(ref_props: list[float], observed: np.ndarray, edges: list[float]) -> float:
    """PSI between reference proportions and observed values."""
    obs = np.asarray(observed, dtype=float)
    if len(obs) == 0:
        return 0.0
    bins = np.digitize(obs, edges)
    counts = np.bincount(bins, minlength=len(edges) + 1)
    obs_props = counts / len(obs)
    ref = np.asarray(ref_props, dtype=float)
    return float(np.sum((obs_props - ref) * np.log((obs_props + EPS) / (ref + EPS))))


def ks_statistic(observed: np.ndarray, ref_quantiles: list[float]) -> float:
    """Two-sample KS statistic against the stored reference quantile grid."""
    from scipy.stats import ks_2samp

    if len(observed) == 0:
        return 0.0
    return float(ks_2samp(np.asarray(observed, dtype=float), np.asarray(ref_quantiles)).statistic)


def window_drift(
    design: np.ndarray,
    feature_names: list[str],
    reference: dict,
    threshold: float = PSI_ALERT,
    min_window: int = 30,
) -> dict:
    """PSI/KS for every feature in a window; flag features over `threshold`.

    A window smaller than `min_window` rows is reported but never alerted on:
    a handful of rows cannot estimate a distribution.
    """
    n = int(design.shape[0])
    sufficient = n >= min_window
    features: dict[str, dict] = {}
    alerts: list[str] = []
    for j, name in enumerate(feature_names):
        ref = reference[name]
        col = design[:, j]
        p = psi(ref["props"], col, ref["edges"])
        k = ks_statistic(col, ref["quantiles"])
        is_alert = bool(sufficient and p > threshold)
        if is_alert:
            alerts.append(name)
        features[name] = {"psi": round(p, 4), "ks": round(k, 4), "alert": is_alert}
    return {
        "n": n,
        "sufficient_data": sufficient,
        "min_window": min_window,
        "threshold": threshold,
        "features": features,
        "alerts": alerts,
        "alert": bool(alerts),
    }
