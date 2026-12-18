#!/usr/bin/env python3
"""Write results.json: model metrics, serving latency and baseline drift.

    python3 scripts/benchmark.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import app as service  # noqa: E402
from src.monitoring import window_drift  # noqa: E402
from src.train import stratified_split  # noqa: E402

ARTIFACT = ROOT / "artifacts" / "model.pkl"
DATA = ROOT / "data" / "german_credit.csv"
OUT = ROOT / "results.json"
N_REQUESTS = 500


def main() -> int:
    os.chdir(ROOT)
    art = pickle.loads(ARTIFACT.read_bytes())

    df = pd.read_csv(DATA)
    y = df["default"].to_numpy().astype(int)
    _, _, test_idx = stratified_split(y)

    # --- serving latency (in-process TestClient, includes request parsing) ---
    service.configure(db_path=os.path.join(tempfile.mkdtemp(), "bench.db"))
    client = TestClient(service.app)
    sample = df.drop(columns=["default"]).iloc[0].to_dict()
    sample["credit_amount"] = float(sample["credit_amount"])
    for k in ("duration_months", "installment_rate", "residence_since",
              "age_years", "existing_credits", "num_dependents"):
        sample[k] = int(sample[k])

    # warm-up
    for _ in range(20):
        client.post("/predict", json=sample)

    lat = []
    for _ in range(N_REQUESTS):
        t0 = time.perf_counter()
        r = client.post("/predict", json=sample)
        lat.append((time.perf_counter() - t0) * 1000.0)
        r.raise_for_status()

    lat.sort()
    def pct(p: float) -> float:
        return lat[min(len(lat) - 1, int(p * len(lat)))]

    latency = {
        "n_requests": N_REQUESTS,
        "p50_ms": round(pct(0.50), 3),
        "p95_ms": round(pct(0.95), 3),
        "p99_ms": round(pct(0.99), 3),
        "mean_ms": round(sum(lat) / len(lat), 3),
        "note": "in-process TestClient timing; includes JSON parsing and SQLite logging",
    }

    # --- baseline drift on the held-out test split ---
    design_test = art["encoder"].transform(df.iloc[test_idx])
    d = window_drift(design_test, art["feature_names"], art["reference"])
    max_psi = max((f["psi"] for f in d["features"].values()), default=0.0)
    drift_baseline = {
        "window": "held-out test split",
        "n": d["n"],
        "threshold": d["threshold"],
        "max_psi": round(max_psi, 4),
        "alert": d["alert"],
        "alerts": d["alerts"],
    }

    results = {
        "model": {
            "model_version": art["model_version"],
            "trained_on": art["trained_on"],
            "model_type": art["model_type"],
            "n_features": len(art["feature_names"]),
            "threshold": art["threshold"],
            **art["metrics"],
        },
        "latency": latency,
        "drift_baseline": drift_baseline,
    }
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
