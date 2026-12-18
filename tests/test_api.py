"""API contract tests: validation, determinism, logging, drift, metrics."""
import copy

from tests.conftest import SAMPLE


def test_health_200(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_version"]


def test_model_info(client):
    body = client.get("/model/info").json()
    assert 0.0 < body["threshold"] < 1.0
    assert body["n_features"] == 61
    assert body["model_type"] == "logistic_regression_l2"


def test_predict_is_deterministic(client, sample):
    a = client.post("/predict", json=sample).json()
    b = client.post("/predict", json=sample).json()
    assert a["score"] == b["score"]
    assert a["prediction"] == b["prediction"]
    assert 0.0 <= a["score"] <= 1.0
    assert a["prediction"] in (0, 1)


def test_missing_field_is_rejected(client, sample):
    bad = copy.deepcopy(sample)
    del bad["credit_amount"]
    assert client.post("/predict", json=bad).status_code == 422


def test_wrong_type_is_rejected(client, sample):
    bad = copy.deepcopy(sample)
    bad["duration_months"] = "six"
    assert client.post("/predict", json=bad).status_code == 422


def test_unknown_category_is_rejected(client, sample):
    bad = copy.deepcopy(sample)
    bad["purpose"] = "A47"  # not in the training vocabulary
    assert client.post("/predict", json=bad).status_code == 422


def test_out_of_range_value_is_rejected(client, sample):
    bad = copy.deepcopy(sample)
    bad["age_years"] = 5
    assert client.post("/predict", json=bad).status_code == 422


def test_extra_field_is_rejected(client, sample):
    bad = copy.deepcopy(sample)
    bad["unexpected"] = 1
    assert client.post("/predict", json=bad).status_code == 422


def test_batch_returns_one_prediction_per_row(client, sample):
    r = client.post("/predict/batch", json=[sample, sample, sample])
    assert r.status_code == 200
    body = r.json()
    assert body["n"] == 3
    assert len(body["predictions"]) == 3
    assert all(p["prediction"] in (0, 1) for p in body["predictions"])


def test_drift_is_silent_before_min_window(client, sample):
    client.post("/predict", json=sample)
    d = client.get("/drift").json()
    assert d["n"] == 1
    assert d["sufficient_data"] is False
    assert d["alert"] is False


def test_drift_reports_per_feature_metrics_after_window(client, sample):
    for _ in range(35):
        client.post("/predict", json=sample)
    d = client.get("/drift").json()
    assert d["n"] >= 35
    assert d["sufficient_data"] is True
    assert len(d["features"]) == 61
    assert all("psi" in f and "ks" in f for f in d["features"].values())


def test_metrics_exposes_expected_series(client, sample):
    client.post("/predict", json=sample)
    text = client.get("/metrics").text
    for needle in (
        "predict_requests_total",
        "predict_latency_ms_bucket",
        "predict_latency_ms_count",
        "predict_positive_ratio",
        "drift_alert",
        "feature_psi_max",
    ):
        assert needle in text
    assert "# TYPE predict_requests_total counter" in text


def test_predictions_are_logged_to_sqlite(client, sample, tmp_path):
    client.post("/predict", json=sample)
    from src import store

    rows = store.recent_predictions(str(tmp_path / "monitor.db"), limit=10)
    assert len(rows) == 1
    assert rows[0]["features"]["age_years"] == SAMPLE["age_years"]
    assert rows[0]["model_version"]


def test_artifact_is_loaded_from_disk():
    import pickle
    from pathlib import Path

    art = pickle.loads(Path("artifacts/model.pkl").read_bytes())
    assert art["model_version"] == "v1.0.0"
    assert len(art["coef"]) == len(art["feature_names"]) == 61
