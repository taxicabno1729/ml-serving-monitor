"""FastAPI service: model serving, request logging, drift and Prometheus metrics."""
from __future__ import annotations

import os
import pickle
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse

from src import store
from src.monitoring import PSI_ALERT, window_drift
from src.schema import CreditApplication

APP_START = time.time()

_state: dict = {
    "db": os.environ.get("MONITOR_DB", store.DEFAULT_DB),
    "artifact_path": os.environ.get("MODEL_PATH", "artifacts/model.pkl"),
    "artifact": None,
}

_COUNTS: dict[tuple[str, int], int] = {}
_LAT_MS: list[float] = []
_POSITIVES = 0
_N_PRED = 0
_LOCK = threading.Lock()
_BUCKETS = [1, 2, 5, 10, 25, 50, 100, 250, 500, 1000]


def configure(db_path: str | None = None, model_path: str | None = None) -> None:
    """Point the service at a different log DB / model artifact (used by tests)."""
    if db_path:
        _state["db"] = db_path
    if model_path:
        _state["artifact_path"] = model_path
    _state["artifact"] = None


def artifact() -> dict:
    if _state["artifact"] is None:
        path = Path(_state["artifact_path"])
        if not path.exists():
            raise RuntimeError(f"model artifact not found: {path}")
        with path.open("rb") as f:
            _state["artifact"] = pickle.load(f)
    return _state["artifact"]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + float(np.exp(-z)))
    ez = float(np.exp(z))
    return ez / (1.0 + ez)


def _score(rec: CreditApplication) -> float:
    art = artifact()
    x = art["encoder"].transform_records([rec.model_dump()])[0]
    return _sigmoid(float(x @ art["coef"] + art["intercept"]))


def _record(rec: CreditApplication, score: float) -> int:
    art = artifact()
    prediction = int(score >= art["threshold"])
    store.log_prediction(
        _state["db"], rec.model_dump(), score, prediction, art["model_version"]
    )
    global _POSITIVES, _N_PRED
    with _LOCK:
        _N_PRED += 1
        _POSITIVES += prediction
    return prediction


app = FastAPI(title="ML Serving + Monitoring", version="1.0.0")


@app.middleware("http")
async def record_latency(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000.0
    path = request.url.path
    if path.startswith("/predict"):
        with _LOCK:
            _LAT_MS.append(duration_ms)
            key = (path, response.status_code)
            _COUNTS[key] = _COUNTS.get(key, 0) + 1
    return response


@app.get("/health")
def health() -> dict:
    try:
        art = artifact()
        return {
            "status": "ok",
            "model_version": art["model_version"],
            "uptime_s": round(time.time() - APP_START, 1),
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/model/info")
def model_info() -> dict:
    art = artifact()
    return {
        "model_version": art["model_version"],
        "trained_on": art["trained_on"],
        "model_type": art["model_type"],
        "threshold": art["threshold"],
        "n_features": len(art["feature_names"]),
        "metrics": art["metrics"],
    }


@app.post("/predict")
def predict(rec: CreditApplication) -> dict:
    score = _score(rec)
    prediction = _record(rec, score)
    art = artifact()
    return {
        "score": round(score, 6),
        "prediction": prediction,
        "threshold": art["threshold"],
        "model_version": art["model_version"],
    }


@app.post("/predict/batch")
def predict_batch(items: list[CreditApplication]) -> dict:
    if len(items) > 1000:
        raise HTTPException(status_code=413, detail="batch too large (max 1000)")
    out = []
    for rec in items:
        score = _score(rec)
        out.append({"score": round(score, 6), "prediction": _record(rec, score)})
    return {"predictions": out, "n": len(out), "model_version": artifact()["model_version"]}


@app.get("/drift")
def drift(window: int = Query(default=500, ge=1, le=5000)) -> dict:
    rows = store.recent_predictions(_state["db"], limit=window)
    if not rows:
        return {"n": 0, "threshold": PSI_ALERT, "features": {}, "alerts": [], "alert": False}
    art = artifact()
    design = art["encoder"].transform_records([r["features"] for r in rows])
    return window_drift(design, art["feature_names"], art["reference"], PSI_ALERT)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    lines: list[str] = []
    lines.append("# HELP predict_requests_total Prediction requests by endpoint/status")
    lines.append("# TYPE predict_requests_total counter")
    with _LOCK:
        counts = dict(_COUNTS)
        lat = list(_LAT_MS)
        positives, n_pred = _POSITIVES, _N_PRED
    for (endpoint, status), n in sorted(counts.items()):
        lines.append(
            f'predict_requests_total{{endpoint="{endpoint}",status="{status}"}} {n}'
        )

    lines.append("# HELP predict_latency_ms Prediction request latency in milliseconds")
    lines.append("# TYPE predict_latency_ms histogram")
    for le in _BUCKETS:
        n = sum(1 for x in lat if x <= le)
        lines.append(f'predict_latency_ms_bucket{{le="{le}"}} {n}')
    lines.append(f'predict_latency_ms_bucket{{le="+Inf"}} {len(lat)}')
    lines.append(f"predict_latency_ms_sum {sum(lat):.3f}")
    lines.append(f"predict_latency_ms_count {len(lat)}")

    ratio = (positives / n_pred) if n_pred else 0.0
    lines.append("# HELP predict_positive_ratio Share of predictions classified positive")
    lines.append("# TYPE predict_positive_ratio gauge")
    lines.append(f"predict_positive_ratio {ratio:.4f}")

    alert = 0.0
    max_psi = 0.0
    try:
        d = drift(window=500)
        alert = 1.0 if d.get("alert") else 0.0
        if d.get("features"):
            max_psi = max(f["psi"] for f in d["features"].values())
    except Exception:
        pass
    lines.append("# HELP drift_alert 1 when any feature PSI exceeds the alert threshold")
    lines.append("# TYPE drift_alert gauge")
    lines.append(f"drift_alert {alert}")
    lines.append("# HELP feature_psi_max Maximum PSI across monitored features")
    lines.append("# TYPE feature_psi_max gauge")
    lines.append(f"feature_psi_max {max_psi:.4f}")
    return "\n".join(lines) + "\n"
