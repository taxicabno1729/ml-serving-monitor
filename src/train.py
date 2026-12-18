#!/usr/bin/env python3
"""Train the credit-risk model and write artifacts/model.pkl.

The model is L2-regularised logistic regression fitted with scipy's L-BFGS.
scikit-learn is not used: it is not installed on the build machine, and a
50-line numpy/scipy fit is fully deterministic and inspectable.

    python3 -m src.train
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.features import Encoder
from src.metrics import (
    brier_score,
    classification_at,
    expected_calibration_error,
    roc_auc,
)
from src.monitoring import reference_stats

DATA = Path("data/german_credit.csv")
ARTIFACT = Path("artifacts/model.pkl")
MODEL_VERSION = "v1.0.0"
TRAINED_ON = "2026-12-18"
L2 = 1.0


def stratified_split(y: np.ndarray, seed: int = 42):
    """70 / 15 / 15 stratified split."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    parts = ([], [], [])
    for cls in (0, 1):
        c = idx[y == cls].copy()
        rng.shuffle(c)
        n = len(c)
        a, b = int(n * 0.70), int(n * 0.85)
        parts[0].extend(c[:a])
        parts[1].extend(c[a:b])
        parts[2].extend(c[b:])
    return tuple(np.array(sorted(p)) for p in parts)  # type: ignore[return-value]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = L2):
    """Minimise mean log-loss + L2/2n * ||w||^2 via L-BFGS."""
    n, d = X.shape

    def objective(w: np.ndarray):
        coef, intercept = w[:-1], w[-1]
        z = X @ coef + intercept
        # log-loss via logaddexp for numerical stability
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z)) + l2 / (2 * n) * float(coef @ coef)
        p = _sigmoid(z)
        g_coef = X.T @ (p - y) / n + l2 / n * coef
        g_b = float(np.mean(p - y))
        return loss, np.append(g_coef, g_b)

    res = minimize(objective, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return res.x[:-1], float(res.x[-1])


def choose_threshold(y_val: np.ndarray, scores_val: np.ndarray) -> float:
    """Pick the threshold that maximises F1 on the validation split."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.91, 0.01):
        f1 = classification_at(y_val, scores_val, float(t))["f1"]
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return round(best_t, 2)


def main() -> int:
    df = pd.read_csv(DATA)
    y = df["default"].to_numpy().astype(int)
    train_idx, val_idx, test_idx = stratified_split(y)

    encoder = Encoder.fit(df.iloc[train_idx])
    X_all = encoder.transform(df)
    X_tr, y_tr = X_all[train_idx], y[train_idx]
    X_va, y_va = X_all[val_idx], y[val_idx]
    X_te, y_te = X_all[test_idx], y[test_idx]

    coef, intercept = fit_logistic(X_tr, y_tr)
    scores_va = _sigmoid(X_va @ coef + intercept)
    threshold = choose_threshold(y_va, scores_va)
    scores_te = _sigmoid(X_te @ coef + intercept)

    metrics = {
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "auc_val": round(roc_auc(y_va, scores_va), 4),
        "auc_test": round(roc_auc(y_te, scores_te), 4),
        **{
            f"test_{k}": v
            for k, v in classification_at(y_te, scores_te, threshold).items()
        },
        "brier_test": round(brier_score(y_te, scores_te), 4),
        "ece_test": round(expected_calibration_error(y_te, scores_te), 4),
    }

    artifact = {
        "model_version": MODEL_VERSION,
        "trained_on": TRAINED_ON,
        "model_type": "logistic_regression_l2",
        "l2": L2,
        "encoder": encoder,
        "coef": coef,
        "intercept": intercept,
        "threshold": threshold,
        "metrics": metrics,
        "feature_names": encoder.feature_names,
        "reference": reference_stats(X_tr, encoder.feature_names),
    }
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    with ARTIFACT.open("wb") as f:
        pickle.dump(artifact, f)

    print(f"wrote {ARTIFACT} ({ARTIFACT.stat().st_size/1024:.0f} KB)")
    print(f"model_version={MODEL_VERSION} threshold={threshold} auc_test={metrics['auc_test']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
