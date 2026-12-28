# ml-serving-monitor

Serve a credit-risk model behind FastAPI with request logging, PSI/KS drift monitoring and Prometheus metrics — end to end, tested, Dockerised.

Most portfolios stop at "I trained a model". This one is the other half: a model in a service, with the monitoring that tells you when its inputs have moved.

## Live demo

- **Swagger UI:** https://ml-serving-monitor.onrender.com/docs
- **Health:** https://ml-serving-monitor.onrender.com/health

Hosted on Render's free plan; the service sleeps when idle (first load 30–60 s), its SQLite request/drift history is ephemeral, and there is no root page — use `/docs`.

## What runs

| Piece | Where |
|---|---|
| Training (L2 logistic regression, scipy L-BFGS) | `src/train.py` → `artifacts/model.pkl` |
| Feature encoding (one-hot + standardise, fitted on train) | `src/features.py` |
| Pydantic request schema (categories, types, bounds) | `src/schema.py` |
| API: `/predict`, `/predict/batch`, `/model/info`, `/health`, `/drift`, `/metrics` | `src/app.py` |
| Request logging (SQLite) | `src/store.py` |
| PSI / KS drift statistics | `src/monitoring.py` |
| Metrics benchmark → `results.json` | `scripts/benchmark.py` |

## Model

- **Data:** UCI German Credit (1,000 rows, 20 features, 30% defaults), committed as `data/german_credit.csv`; `scripts/prepare_data.py` documents the conversion from the raw UCI file.
- **Model:** logistic regression with L2 (λ = 1.0), fitted with `scipy.optimize.minimize` (L-BFGS). No scikit-learn on the build machine — the fit is ~50 lines of numpy/scipy and deterministic.
- **Split:** stratified 70 / 15 / 15. Threshold chosen on the **validation** split (max F1), reported on the untouched test split.
- **Encoding:** one-hot for the 13 categorical codes + standardised numeric; category levels, means and stds are stored inside the artifact so serving and training cannot drift apart.
- **Artifact:** `artifacts/model.pkl` (62 KB) — coefficients, encoder, threshold, metrics, and the reference distribution (decile edges, bin proportions, 101-point quantile grid) used for drift.

## Results (from `results.json`)

| Metric | Value |
|---|---|
| Test AUC | **0.843** (val AUC 0.750 — n = 151, noisy) |
| Threshold | 0.23 (max F1 on validation) |
| Test precision / recall / F1 | 0.565 / 0.867 / 0.684 |
| Brier / ECE (10 bins) | 0.143 / 0.085 |
| Latency, 500 calls (TestClient) | p50 **13.1 ms** · p95 54.6 ms · p99 143.8 ms |
| Baseline drift on held-out split | max PSI 0.098 (threshold 0.2) → no alert |

The threshold favours recall (0.87) over precision (0.57): in credit-risk screening a missed default is usually the expensive error, and the threshold is a business choice made offline and monitored online.

## Monitoring

- **Request log:** every `/predict` writes features (JSON), score, prediction, model version and UTC timestamp to SQLite (`monitor.db`, override with `MONITOR_DB`).
- **Drift:** `GET /drift?window=500` compares the most recent logged window against the training reference — **PSI** on decile bins and **KS** against a 101-point reference quantile grid, per feature. An alert is raised when any PSI > 0.2 **and** the window has at least 30 rows (a handful of requests cannot estimate a distribution).
- **Prometheus** (`GET /metrics`, text format): `predict_requests_total{endpoint,status}`, `predict_latency_ms` histogram, `predict_positive_ratio`, `drift_alert`, `feature_psi_max`.

## Run it

```bash
pip install -r requirements.txt
python3 -m src.train              # writes artifacts/model.pkl
python3 scripts/benchmark.py      # writes results.json
python3 -m pytest -q              # 32 tests
uvicorn src.app:app --port 8000   # or: docker build -t ml-serving-monitor . && docker run -p 8000:8000 ml-serving-monitor
```

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "checking_status":"A11","credit_history":"A34","purpose":"A43","savings_status":"A65",
  "employment_since":"A75","personal_status":"A93","other_parties":"A101","property":"A121",
  "other_payment_plans":"A143","housing":"A152","job":"A173","telephone":"A192",
  "foreign_worker":"A201","duration_months":6,"credit_amount":1169,"installment_rate":4,
  "residence_since":4,"age_years":67,"existing_credits":2,"num_dependents":1}'
# {"score":0.045569,"prediction":0,"threshold":0.23,"model_version":"v1.0.0"}
curl -s localhost:8000/drift | head -c 400
curl -s localhost:8000/metrics | head -20
```

## Tests (`pytest -q` → 32 passed)

- **API contract:** health 200; `/model/info`; deterministic score for the same input; 422 on missing field, wrong type, unknown category, out-of-range value and extra field; batch returns one prediction per row.
- **Monitoring:** drift silent below the minimum window; per-feature PSI/KS after a window; PSI 0 for identical distributions, large for disjoint, monotone with shift; KS 0 for identical samples, 1 for disjoint; alerts on a shifted distribution and not on an i.i.d. one.
- **Metric maths:** AUC (including ties), precision/recall at a threshold, Brier, ECE.
- **Artifact/results:** `results.json` matches the committed artifact; latency ordering sane; an i.i.d. holdout does not trip the drift alert.

## Limitations

- **Single-node SQLite log** — fine for a demo; production wants a queue or columnar store.
- **No auth or rate limiting** on the endpoints.
- **No automatic reference refresh** — drift is measured against the training distribution; a deliberate rolling reference would be the next step.
- **No prediction-drift tracking yet** (labels arrive late); only feature drift is monitored.
- **Latency is in-process TestClient**, so numbers include JSON parsing but not a real network hop.
- **AUC on 150 test rows is noisy** — the val/test gap (0.75 vs 0.84) is sample size, not a change in model.
