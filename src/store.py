"""SQLite request log — the first monitoring primitive.

Every prediction writes the raw features, score, prediction and model version.
Drift is computed from this log, so logging must work before any dashboard does.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone

DEFAULT_DB = os.environ.get("MONITOR_DB", "monitoring.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    model_version TEXT NOT NULL,
    score REAL NOT NULL,
    prediction INTEGER NOT NULL,
    features TEXT NOT NULL
)
"""


def connect(path: str = DEFAULT_DB) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute(SCHEMA)
    return con


def log_prediction(
    path: str,
    features: dict,
    score: float,
    prediction: int,
    model_version: str,
) -> None:
    con = connect(path)
    try:
        con.execute(
            "INSERT INTO predictions (ts, model_version, score, prediction, features)"
            " VALUES (?,?,?,?,?)",
            (
                datetime.now(timezone.utc).isoformat(),
                model_version,
                float(score),
                int(prediction),
                json.dumps(features),
            ),
        )
        con.commit()
    finally:
        con.close()


def recent_predictions(path: str, limit: int = 500) -> list[dict]:
    """Most recent log rows, oldest-first within the window."""
    con = connect(path)
    try:
        rows = con.execute(
            "SELECT ts, model_version, score, prediction, features"
            " FROM predictions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        con.close()
    out = []
    for ts, mv, score, pred, feats in reversed(rows):
        out.append(
            {
                "ts": ts,
                "model_version": mv,
                "score": score,
                "prediction": pred,
                "features": json.loads(feats),
            }
        )
    return out


def count_predictions(path: str) -> int:
    con = connect(path)
    try:
        return int(con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
    finally:
        con.close()
