"""Offline metric maths on known inputs."""
import numpy as np

from src.metrics import (
    brier_score,
    classification_at,
    expected_calibration_error,
    roc_auc,
)


def test_auc_known_partial_ordering():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    assert abs(roc_auc(y, s) - 0.75) < 1e-9


def test_auc_perfect_and_reversed():
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


def test_auc_handles_ties():
    y = np.array([0, 1])
    assert roc_auc(y, np.array([0.5, 0.5])) == 0.5


def test_classification_at_threshold():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.4, 0.6, 0.1])
    out = classification_at(y, s, 0.5)
    assert out == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 2, "fp": 0, "fn": 0}


def test_classification_at_lower_threshold_trades_precision_for_recall():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.4, 0.6, 0.1])
    out = classification_at(y, s, 0.2)
    assert out["tp"] == 2 and out["fp"] == 1
    assert out["precision"] == round(2 / 3, 4)


def test_brier_score_extremes():
    assert brier_score(np.array([1, 0]), np.array([1.0, 0.0])) == 0.0
    assert brier_score(np.array([1, 0]), np.array([0.0, 1.0])) == 1.0


def test_ece_on_known_predictions():
    # one confident hit (0.9 vs 1) and one confident miss (0.1 vs 0)
    ece = expected_calibration_error(np.array([1, 0]), np.array([0.9, 0.1]))
    assert abs(ece - 0.1) < 1e-9
