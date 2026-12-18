"""results.json must agree with the committed model artifact."""
import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_results_model_section_matches_artifact():
    art = pickle.loads((ROOT / "artifacts" / "model.pkl").read_bytes())
    res = json.loads((ROOT / "results.json").read_text())
    for key, value in art["metrics"].items():
        assert res["model"][key] == value, key
    assert res["model"]["threshold"] == art["threshold"]
    assert res["model"]["model_version"] == art["model_version"]
    assert res["model"]["n_features"] == len(art["feature_names"])


def test_results_latency_is_plausible():
    res = json.loads((ROOT / "results.json").read_text())
    lat = res["latency"]
    assert lat["n_requests"] == 500
    assert 0 < lat["p50_ms"] <= lat["p95_ms"] <= lat["p99_ms"]


def test_baseline_drift_does_not_alert_on_its_own_test_split():
    """Sanity: an i.i.d. holdout should not trip the drift alert."""
    res = json.loads((ROOT / "results.json").read_text())
    assert res["drift_baseline"]["alert"] is False
    assert res["drift_baseline"]["max_psi"] < res["drift_baseline"]["threshold"]
