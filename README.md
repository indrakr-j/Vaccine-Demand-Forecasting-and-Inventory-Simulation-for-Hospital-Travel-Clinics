# Vaccine Intelligence Platform

**A Data-Driven Framework for Vaccine Demand Forecasting and Inventory Simulation in a Hospital Travel Clinic**

This app contains **two products** sharing one backend and one data layer:

1. **Vaccine Intelligence Platform** — the authenticated demand-forecasting and
   inventory workspace built earlier in this repository (see "Architecture" below).
2. **Model Workbench** — a professional, login-gated admin/user ML platform with
   authentication, role-based modules, dataset management, model training,
   confusion-matrix/accuracy evaluations and user prediction logs.

The professional UI uses Sora + JetBrains Mono, a clean slate light/dark theme
with live CSS-variable coloring on the Canvas charts, a mirror-certifying footer
notice, and complete responsive layout.

---

## Model Workbench — products overview

### Quickstart

Default admin (production should override with `ADMIN_EMAIL`/`ADMIN_PASSWORD`):

- Email: `admin@vwplat.local`
- Password: `ChangeMe@2026`

Log in at `/login` (or `/admin/login`). All state is persisted in PostgreSQL via SQLAlchemy.

### Admin console — modules (sidebar order)

| Module | Endpoint | What it does |
| ------ | -------- | ------------ |
| Home page | `/admin/` | Overview stats: datasets, trainings, users, predictions, model usage |
| Upload Dataset | `/admin/upload` | CSV upload (multipart) or synthetic dataset generation |
| View Dataset | `/admin/datasets` | Browse all datasets; preview columns, sample rows, missing values |
| Pre-Processing | `/admin/preprocess/<id>` | View/edit stored preprocessing steps (impute, standardize, one-hot, drop) |
| Training Dataset | `/admin/train` | Train a new model run: dataset, backend, test size, seed |
| Testing Dataset | `/admin/test` | Evaluate a stored run on a fresh held-out split |
| View Results | `/admin/results` | Accuracy, classification report, confusion matrix |
| View Graphs | `/admin/graphs` | Confusion-matrix heatmap + accuracy charts |
| View User data | `/admin/users` | All accounts with roles, activity counters, last login; deactivation toggles |
| View User History Data | `/admin/history` | Audit trail (register/login/logout/upload/train/predict/toggle) for every user |
| User Predicted Results | `/admin/predictions` | Prediction log: user, model, rows, accuracy, truth, timestamps |
| Logout | `/logout` | Sign out of the console |

### User workspace — modules

| Module | Endpoint | What it does |
| ------ | -------- | ------------ |
| User HomePage | `/user/` | User datasets, models, predictions and activity |
| Test Or Predict the data | `/user/predict` | Upload CSV or paste CSV rows; runs inference; optional truth labels for accuracy |
| View Results | `/user/results` | User's prediction records with details (model, labels, inputs) |
| View Performances Results | `/user/performances` | Aggregated accuracy over predictions + models |
| View Graphs | `/user/graphs` | Aggregated confusion matrix + accuracy over runs + label distribution |
| Logout | `/logout` | Sign out of the user workspace |

### Admin console user account changes (View User data)

- Admins can **deactivate** any account — no new logins are permitted until re-activated.
- Activation is stored on the `users` table; the admin console surfaces it.

### Workbench data model

The workbench persists to PostgreSQL (`users`, `datasets`, `trainings`, `user_predictions`, `audit_log`), while fitted model artifacts are saved to `data/workbench/artifacts` (joblib) and uploads to `data/workbench/uploads`.

| Table | Purpose |
| ----- | ------- |
| `users` | Accounts (email, password hash, role, active, login counts, timestamps) |
| `datasets` | Uploaded CSVs (path, row count, target, preprocess steps) |
| `trainings` | Model runs (dataset, model key/label, params, metrics, report, CM, artifact, split seed) |
| `user_predictions` | User inference records (inputs, predicted labels, scores, truth, accuracy, CM) |
| `audit_log` | Full activity history: login, logout, register, upload, train, predict, toggle |

### Architecture of the workbench layer

```
routers/workbench/auth_pages.py     — Login / Register / Logout (roles: admin, user)
routers/workbench/admin_pages.py    — Admin dashboard, upload, datasets, preprocess, train, test, results, graphs, users, history, predictions
routers/workbench/user_pages.py     — User home, predict, results, performances, graphs
routers/workbench/__init__.py       — Router registration, admin seeding
services/workbench/auth.py          — Session auth, CSRF, PBKDF2 password hashing, roles
services/workbench/store.py         — PostgreSQL SQLAlchemy ORM queries, stats aggregation
services/workbench/pipeline.py       — Datasets, preprocess, train, predict, run_test_split, performance views
static/css/workbench/{workbench,admin,user,auth}.css        — Professional styling (light/dark)
static/js/workbench/{theme,app,auth,admin}.js                — Tiny interactivity
static/js/core/charts.js                                     — Canvas engine (line, histogram, bars, matrix heatmap)
templates/workbench/**                                       — Jinja shells for all modules
tests/test_auth.py, tests/test_workbench.py                  — Full coverage of both surfaces
```

---


IEEE Access · DOI [10.1109/ACCESS.2026.3685781](https://doi.org/10.1109/ACCESS.2026.3685781)

© 2026 IEEE Occupational Safety & AI Systems. All rights reserved. Certified site-specific safety review required. SCS104

---

## Overview

Vaccine Intelligence Platform is a production-grade Python + FastAPI + PostgreSQL
+ machine-learning application that turns the research framework above into an interactive
hospital travel-clinic workspace. It forecasts daily vaccine demand with gradient boosting,
converts forecast uncertainty into dynamic reorder points, searches for an order quantity
that satisfies both an availability target and a days-of-supply band, and audits the
resulting policy with a 180-day FIFO replay.

The platform manages four vaccine families:

| Code | Vaccine | Clinical context | Lead time |
| ---- | ------- | ---------------- | --------- |
| `DPT` | DPT (Tdap) | Adult boosters, pre-travel and occupational programmes | 5 days |
| `FLU` | Influenza | Strong winter seasonality, government bookings | 5 days |
| `JEC` | Japanese Encephalitis | Sparse, zero-inflated traveller demand | 5 days |
| `VER` | Rabies (Verorab) | Highly variable post-exposure prophylaxis | 5 days |

Every result is reproducible. Synthetic demand is generated from a stable SHA-256 seed,
models are trained deterministically, and Monte Carlo scenarios use a fixed seed derived
from the active dataset version.

> Decision support only. This application is not clinical advice, and every deployment
> requires a certified site-specific safety review.

---

## Highlights

- **Leakage-safe forecasting.** Trailing winsorisation, PACF lag selection, lagged demand,
  shifted rolling means (7/14/90/365 days), calendar terms and advance bookings. No feature
  ever sees future demand.
- **Two boosting backends, one automatic choice.** XGBoost and LightGBM are tuned with
  Optuna TPE over three expanding-window `TimeSeriesSplit` folds. The lower cross-validation
  MAE wins; optional CatBoost, LSTM and Prophet rows degrade gracefully to `unavailable`.
- **Recursive multi-step forecasts** for horizons from 7 to 180 days, with 5–95% interval
  bands from a rolling-origin residual bootstrap.
- **Research metrics.** MAE, RMSE, MAPE and MCAPE (window = 5 days, zero-sum windows
  skipped and reported).
- **Daily dynamic reorder points.** `ROP = DLT + SS`, `SS = e_p × LT`, where `e_p` is the
  positive p-th percentile of out-of-fold forecast errors.
- **8000-iteration Monte Carlo** (vectorised NumPy), two-phase order-quantity search,
  day-by-day ROP recalibration and unit-level reconciliation.
- **Policy constraints.** Stock-out probability `θ = 5%` by default and a 45–60 day
  days-of-supply band, with VaR 5/95 reporting.
- **180-day FIFO replay** for P50, P95 and P99 policies, including stock-out days, order
  cadence and batch depletion.
- **Premium clinical UI.** Deep-teal glassmorphism, Sora + JetBrains Mono, an animated
  scientific background and hand-written Canvas 2D charts with no chart library.
- **Operational hardening.** Typed error envelopes (`400`, `401`, `404`, `422`, `500`),
  response caching (TTL 300 s), rate limiting, request IDs, CSP, structured JSON logging
  and container health checks.

---

## Architecture

The codebase follows a strict layered design. Controllers are thin; all domain logic lives
in services; services never import FastAPI.

```
app/
├── __init__.py                 # FastAPI application factory, middleware, security headers
├── db.py                       # PostgreSQL SQLAlchemy engine, ORM models, session helpers
├── extensions.py               # Thread-safe TTL response cache and sliding-window rate limiter
├── templating.py               # Jinja2 template configuration and shared context injection
├── routers/                    # FastAPI HTTP layer (validation + cache + delegation only)
│   ├── main.py                 # /, /health, /favicon.ico
│   ├── forecast.py             # POST /api/forecast
│   ├── inventory.py            # POST /api/inventory
│   ├── compare.py              # POST /api/compare
│   ├── replay.py               # POST /api/replay
│   └── admin.py                # /admin and /api/admin/*
├── models/
│   ├── vaccine.py              # Frozen four-vaccine catalogue
│   └── schemas.py              # Framework-free request validators
├── services/
│   ├── __init__.py             # ServiceRegistry composition root
│   ├── data_service.py         # Synthetic generator, CSV ingest, PostgreSQL audit trail
│   ├── feature_engine.py       # Causal feature matrix + recursive feature rows
│   ├── metrics_service.py      # MAE/RMSE/MAPE/MCAPE, histograms, VaR
│   ├── residual_service.py     # Rolling-origin OOF residuals + bootstrap scenarios
│   ├── forecast_service.py     # Tuning, model selection, recursive forecast, benchmarks
│   ├── inventory_service.py    # Dynamic ROP, safety stock, two-phase Q* search, MC KPIs
│   ├── simulation_service.py   # 180-day FIFO replay
│   └── compare_service.py      # Cross-vaccine comparison study
├── utils/
│   ├── caching.py              # Dataset-version-aware cache keys
│   ├── decorators.py           # FastAPI JSON body dependency and structured timing
│   ├── errors.py               # Typed errors and JSON/HTML FastAPI exception handlers
│   ├── json_utils.py           # NumPy/pandas-safe serialisation
│   └── logger.py               # Structured JSON logging
├── static/
│   ├── css/                    # base, background, components
│   ├── img/favicon.svg
│   └── js/
│       ├── core/api.js         # Fetch client, error types, admin token storage
│       ├── core/charts.js      # Canvas engine (line, band, histogram, grouped bars)
│       ├── core/ui.js          # Formatting, pills, toasts, busy states, tables
│       ├── modules/            # forecast, inventory, compare, replay, admin
│       └── main.js             # Navigation, scroll-spy, health probe, bootstrapping
└── templates/                  # Jinja2 workspace + admin + error pages
```

Request flow:

```
HTTP request
   → FastAPI router (validate JSON, apply rate limit, check response cache)
      → ServiceRegistry service (pure Python domain logic)
         → NumPy / pandas / scikit-learn / XGBoost / LightGBM / Optuna / PostgreSQL
   ← JSON-safe payload with X-Cache header and request ID
```

---

## Quick start

### Requirements

- Python **3.11+** (the Docker image pins `python:3.11-slim`)
- A C++ runtime for XGBoost/LightGBM (`libgomp1` on Debian/Ubuntu; bundled wheels on Windows)
- Optional: Docker 24+ and Docker Compose v2 for container deployment

### Local development (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python run.py
```

### Local development (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python run.py
```

Open <http://127.0.0.1:8000> (and interactive OpenAPI docs at <http://127.0.0.1:8000/docs>). The first forecast runs a real tuning search; cached reruns
return in a few seconds.

### Optional benchmark backends

The benchmark table includes CatBoost, LSTM and Prophet when their libraries are installed.
Without them the rows remain visible with an `unavailable` status — the application never
fails because an optional dependency is missing.

```bash
pip install catboost prophet
pip install tensorflow        # LSTM backend
# or: pip install torch      # alternative LSTM backend
```

---

## Configuration

Configuration is environment-driven. Copy `.env.example` to `.env` and adjust:

| Variable | Default | Purpose |
| -------- | ------- | ------- |
| `APP_CONFIG` | `dev` | `dev`, `prod` or `test` preset |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | Development bind address |
| `SECRET_KEY` | `change-me-in-production` | Signed cookie session key |
| `DATABASE_URL` | `postgresql+psycopg2://postgres:postgres@localhost:5432/vaccine_intelligence` | PostgreSQL connection string |
| `POSTGRES_HOST` / `POSTGRES_PORT` | `localhost` / `5432` | PostgreSQL server host and port |
| `POSTGRES_DB` / `POSTGRES_USER` | `vaccine_intelligence` / `postgres` | PostgreSQL database and user |
| `DATA_DIR` | `./data` | Uploaded CSVs and joblib model artefacts |
| `DATA_DAYS` | `1461` | Synthetic history length (four years) |
| `DATA_START` | `2022-01-01` | First synthetic date (post-COVID study window) |
| `OPTUNA_TRIALS` | `3` | Default tuning trials |
| `MAX_OPTUNA_TRIALS` | `20` | Upper bound accepted by the API |
| `DEFAULT_HORIZON` | `90` | Default recursive forecast horizon |
| `MODEL_N_JOBS` | `4` | Parallel threads for boosting libraries |
| `MC_ITERATIONS` | `8000` | Monte Carlo replications |
| `LEAD_TIME_DAYS` | `5` | Fixed procurement lead time |
| `TARGET_DAYS` | `45` | Lower days-of-supply bound (`D_min`) |
| `DMAX_DAYS` | `60` | Upper days-of-supply bound (`D_max`) |
| `STOCKOUT_THETA` | `0.05` | Maximum acceptable stock-out probability |
| `DEFAULT_PERCENTILE` | `95` | Recommended safety-stock percentile |
| `REPLAY_DAYS` | `180` | FIFO replay window |
| `CACHE_TYPE` | `SimpleCache` | In-memory TTL cache backend (`NullCache` disables) |
| `CACHE_TTL_SECONDS` | `300` | Response cache TTL |
| `RATELIMIT_ENABLED` | `true` | Enable FastAPI sliding-window rate limiter |
| `RATELIMIT_DEFAULT` | `600 per hour;120 per minute` | Global limits |
| `ADMIN_TOKEN` | empty | Protects mutating admin endpoints when set |
| `ADMIN_EMAIL` | `admin@vwplat.local` | Workbench admin account email (seeded on startup) |
| `ADMIN_PASSWORD` | `ChangeMe@2026` | Workbench admin account password (seeded on startup) |
| `LOG_LEVEL` / `LOG_JSON` | `INFO` / `true` | Structured logging controls |

Generate a production secret:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

---

## Data

### Synthetic series

Real hospital demand is confidential. The paper's data section is reproduced by a seeded,
clinically plausible generator in `app/services/data_service.py`:

- annual seasonality with vaccine-specific peak months;
- a weekly clinic pattern (weekend dip);
- a mild trend and over-dispersed Poisson-like noise;
- vaccine-specific zero inflation (`JEC` and `VER` are intentionally sparse);
- known-future government advance bookings (`advance_bookings`);
- **2020–2021 COVID-disruption years excluded** — the study window starts `2022-01-01`.

Seeds are derived with SHA-256 from the vaccine code, so every run produces the same
series on every machine.

### Uploaded CSV

Use the admin console (`/admin`) or `POST /api/admin/upload` with a multipart form:

| Field | Value |
| ----- | ----- |
| `vaccine` | `DPT`, `FLU`, `JEC` or `VER` |
| `file` | UTF-8 CSV (≤ 8 MB) |

Required columns:

```csv
date,demand
2022-01-01,38
2022-01-02,41
```

Optional column: `advance_bookings`. Uploads must contain at least **365 daily
observations**, non-zero total demand, and dates from **2022-01-01 onward**; rows before
that date are trimmed, and a series entirely inside the excluded window is rejected with
HTTP 400. Duplicate dates are aggregated, missing calendar days are filled with zero demand,
and every upload is recorded in a PostgreSQL audit table. Uploading or resetting a dataset
invalidates both response caches and trained model artefacts.

Use **Reset** in the admin console to restore the synthetic baseline.

---

## Methodology

### Forecasting pipeline

1. **Chronological split.** The final `H` days form the hold-out span; all earlier days are
   training data.
2. **Causal feature engineering** (`feature_engine.py`):
   - trailing median/MAD winsorisation with a 5× band, shifted so no future value leaks;
   - PACF-selected lags (lags 1 and 7 always retained) computed on training data only;
   - lagged demand, shifted rolling means over 7/14/90/365 days;
   - day-of-week, month, weekend, annual sine/cosine and advance bookings.
3. **Tuning** (`forecast_service.py`): Optuna TPE minimises mean MAE across three expanding
   `TimeSeriesSplit` folds for XGBoost and LightGBM. The most recent 600 training rows are
   used for the search; the winning configuration is refitted on the full training window.
   If Optuna is unavailable, a seeded random search is used transparently.
4. **Model selection.** The backend with the lower CV MAE becomes the primary model; the
   other backend is still evaluated on the hold-out span for the benchmark table.
5. **Recursive forecasting.** For each future day, the model predicts one step, the
   prediction is appended to history, features are rebuilt, and the process repeats for
   `H` days (paper Eq. 2).
6. **Residual bootstrap.** Out-of-fold errors from the chronological CV folds form an
   empirical distribution. Resampling these errors produces non-negative 5–95% demand
   bands that preserve skew and zero inflation (paper Eq. 3).
7. **Accuracy.** MAE, RMSE, MAPE and MCAPE with a 5-day window. MCAPE skips windows whose
   observed total is zero and reports the skipped count and window-level standard deviation.

### Inventory pipeline

1. **Lead-time demand:** `DLT = Σ ŷ[t..t+LT-1]` (paper Eq. 7).
2. **Safety stock:** `SS = e_p × LT`, where `e_p` is the positive p-th percentile of OOF
   residuals (paper Eq. 8).
3. **Daily reorder point:** `ROP_t = DLT_t + SS` (paper Eq. 6), recalculated for every
   forecast day.
4. **Monte Carlo:** 8000 residual-bootstrap demand scenarios are simulated day by day
   (paper Eq. 9–10), tracking on-hand inventory, arrivals, unmet demand and days of supply.
5. **Two-phase Q\* search:** phase 1 expands candidate order quantities geometrically;
   phase 2 descends to the best feasible quantity. A reduced screening set accelerates the
   search, then the final KPIs are recomputed on all 8000 scenarios.
6. **Reconciliation.** A unit-level loop adjusts Q\* when sampling noise leaves the policy
   just outside the stock-out target or the days-of-supply band.
7. **Reporting.** Stock-out probability, mean days of supply, VaR 5/95, histogram, phase
   traces and a feasibility verdict.

The recommended operational policy is **P95**. P50 and P99 remain available for sensitivity
analysis.

### FIFO replay

`simulation_service.py` replays observed demand against ex-ante daily reorder points for
P50, P95 and P99. Inventory starts at the day-0 ROP. Orders arrive after the fixed lead time,
batches deplete first-in-first-out, and the payload reports stock-out days, order counts,
average batch duration and a complete batch ledger. Replay is a validation layer, not a
forecast: it uses realised demand to test whether the policy would have held.

---

## Paper → code mapping

| Paper element | Implementation |
| ------------- | -------------- |
| Section II — hospital travel-clinic scope, four vaccine families, fixed lead time | `app/models/vaccine.py` |
| Section III — demand data, seasonality, zero inflation, bookings | `app/services/data_service.py` |
| Section IV-A — causal feature construction (Eq. 1–2) | `app/services/feature_engine.py` |
| Section IV-A — rolling-origin residual bootstrap (Eq. 3) | `app/services/residual_service.py` |
| Section IV-A — MAE, RMSE, MAPE, MCAPE (Eq. 4–5) | `app/services/metrics_service.py` |
| Section IV-A — Optuna tuning, model selection, recursive forecast, benchmark | `app/services/forecast_service.py` |
| Section IV-B — dynamic reorder point and safety stock (Eq. 6–8) | `app/services/inventory_service.py` |
| Section IV-B — Monte Carlo simulation and VaR reporting (Eq. 9–10) | `app/services/inventory_service.py`, `metrics_service.vaR` |
| Section IV-B — FIFO policy replay | `app/services/simulation_service.py` |
| Section V — cross-vaccine comparison study | `app/services/compare_service.py` |
| Research defaults and reproducibility | `config.py` |
| HTTP contract and error handling | `app/blueprints/*`, `app/utils/errors.py` |
| Interactive analytics workspace | `app/templates/*`, `app/static/*` |

---

## API reference

All API responses are JSON. Errors always use:

```json
{
  "error": "validation_error",
  "message": "Human-readable explanation",
  "details": { "field": "horizon" }
}
```

`details` is omitted when there is no structured context. API responses carry
`Cache-Control: no-store`; cached results also expose `X-Cache: HIT`. Every response
includes `X-Request-ID`.

### `POST /api/forecast`

```bash
curl -s http://127.0.0.1:5000/api/forecast \
  -H "Content-Type: application/json" \
  -d '{"vaccine":"DPT","horizon":90,"model":"auto","trials":3}'
```

| Field | Type | Default | Range |
| ----- | ---- | ------- | ----- |
| `vaccine` | string | required | `DPT`, `FLU`, `JEC`, `VER` |
| `horizon` | integer | `90` | 7–180 |
| `model` | string | `auto` | `auto`, `xgboost`, `lightgbm` |
| `trials` | integer | `3` | 1–20 |

Response keys (abridged):

```json
{
  "vaccine": { "code": "DPT", "name": "DPT (Tdap)", "...": "..." },
  "request": { "vaccine": "DPT", "horizon": 90, "model": "auto", "trials": 3 },
  "model": { "key": "lightgbm", "label": "LightGBM", "params": {}, "tuning": {} },
  "best_model": "lightgbm",
  "best_model_label": "LightGBM",
  "cv_scores": [8.1, 13.4, 10.2],
  "split_date": "2025-10-03",
  "train_start": "2022-01-01",
  "train_end": "2025-10-02",
  "chart": {
    "labels": ["..."],
    "actual": [38.0, 41.0],
    "predicted": [null, null, 40.1],
    "lower": [null, null, 31.2],
    "upper": [null, null, 49.8],
    "split_index": 60,
    "split_label": "2025-10-03"
  },
  "metrics": {
    "mae": 10.46,
    "rmse": 14.31,
    "mape": 0.31,
    "mcape": 10.4,
    "mcape_sd": 4.2,
    "mcape_windows": 86,
    "mcape_skipped": 0,
    "evaluation_window": 5
  },
  "residuals": { "values": [], "histogram": {}, "summary": {} },
  "benchmark": [
    { "model": "XGBoost", "mae": 11.2, "mcape": 12.1, "status": "ok", "selected": false },
    { "model": "LightGBM", "mae": 10.46, "mcape": 10.4, "status": "ok", "selected": true },
    { "model": "CatBoost", "mae": null, "mcape": null, "status": "unavailable", "selected": false }
  ],
  "features": { "names": [], "lags": [1, 7, 14], "rolling_windows": [7, 14, 90, 365], "pacf": {}, "rows": 1300, "dropped_warmup_rows": 365 },
  "tuning": { "trials": 3, "best_cv_mae": 10.4, "fold_scores": [], "search_space": {} },
  "notes": [],
  "cached": false
}
```

### `POST /api/inventory`

```bash
curl -s http://127.0.0.1:5000/api/inventory \
  -H "Content-Type: application/json" \
  -d '{"vaccine":"FLU","percentile":95,"horizon":90,"lead_time":5,
       "target_days":45,"dmax":60,"theta":0.05,"model":"auto","trials":3}'
```

| Field | Type | Default | Range |
| ----- | ---- | ------- | ----- |
| `vaccine` | string | required | `DPT`, `FLU`, `JEC`, `VER` |
| `percentile` | integer | `95` | `50`, `95`, `99` |
| `horizon` | integer | `90` | 7–180 |
| `lead_time` | integer | `5` | 1–30 |
| `target_days` | integer | `45` | 7–180 |
| `dmax` | integer | `60` | 10–240, must exceed `target_days` |
| `theta` | number | `0.05` | 0.001–0.50 |
| `model` | string | `auto` | `auto`, `xgboost`, `lightgbm` |
| `trials` | integer | `3` | 1–20 |

Response keys: `rop`, `dlt`, `ss`, `e_p`, `q_star`, `q_base`, `delta`, `iterations`,
`screening_iterations`, `stockout_prob`, `mean_days_of_supply`, `var_5`, `var_95`,
`feasible`, `constraints`, `rop_curve[]`, `forecast_curve[]`, `dos_distribution`,
`phase1_trace[]`, `phase2_trace[]`, `policy`, `notes`, `cached`.

### `POST /api/compare`

```bash
curl -s http://127.0.0.1:5000/api/compare \
  -H "Content-Type: application/json" \
  -d '{"percentile":95,"model":"lightgbm","trials":2}'
```

Runs all four pipelines sequentially (avoids OpenMP oversubscription) and returns
`results[]`, `aggregate`, `chart` (grouped bars), `notes`, `percentile`, `horizon`,
`lead_time`, `generated_at` and `cached`.

### `POST /api/replay`

```bash
curl -s http://127.0.0.1:5000/api/replay \
  -H "Content-Type: application/json" \
  -d '{"vaccine":"DPT","percentile":95,"horizon":180}'
```

`horizon` must be 60–365 (default 180). Response keys: `labels`, `series[]`
(`on_hand`, `rop`, `stockout_indices`, `q_star`), `summary[]` (P50/P95/P99),
`selected` (stock-outs, orders, FIFO batch ledger), `notes`, `cached`.

### Operational endpoints

| Method | Path | Notes |
| ------ | ---- | ----- |
| `GET` | `/health` | Liveness, version, uptime, optional dependency flags |
| `GET` | `/` | Analytics workspace |
| `GET` | `/admin` | Dataset administration console |
| `GET` | `/api/admin/overview` | Datasets, audit events, runtime, dependencies |
| `GET` | `/api/admin/catalogue` | Frozen vaccine catalogue |
| `POST` | `/api/admin/upload` | Multipart CSV replacement |
| `POST` | `/api/admin/reset/<CODE>` | Restore the synthetic baseline |
| `POST` | `/api/admin/cache/clear` | Clear response and model caches |

When `ADMIN_TOKEN` is non-empty, admin API calls require `X-Admin-Token: <token>` (or the
`?token=` query parameter). Missing or invalid tokens return HTTP 401 with
`{"error": "unauthorized"}`.

### Status codes and limits

| Code | Meaning |
| ---- | ------- |
| `200` | Success |
| `400` | Validation error (type, range, missing field, malformed JSON) |
| `401` | Admin token required or invalid |
| `404` | Unknown artefact or route |
| `422` | Well-formed request that violates a domain constraint |
| `500` | Unexpected failure (details are logged, never returned) |

Per-route limits: forecast 24/min, inventory 20/min, compare 8/min, replay 10/min,
admin upload 12/min. The global default is 600/hour and 120/minute. Responses are cached
for 300 seconds, keyed by the request payload **and** the active dataset fingerprint.

---

## Web interface

The single-page workspace contains four sections:

1. **Forecast** — vaccine, horizon, backend and trial controls; MAE/RMSE/MCAPE tiles;
   observed vs recursive forecast with a 5–95% band; residual histogram; benchmark table;
   causal feature chips; tuning notes.
2. **Inventory** — percentile, horizon, lead time, duration band and θ controls; ROP, Q\*,
   stock-out probability, days of supply and VaR tiles; a feasibility banner; daily
   forecast/ROP/DLT chart; DoS histogram; phase search trace.
3. **Compare** — one-click comparison across the four vaccines; aggregate KPIs; per-vaccine
   policy matrix; grouped ROP/Q\* bars; narrative notes.
4. **Replay** — 180-day FIFO replay; three inventory trajectories; percentile selector;
   summary table; stock-out chips; batch depletion ledger.

The interface uses ES modules and Canvas 2D only. Charts are high-DPI aware, resize with
their container, expose accessible `aria-label` summaries and show pointer tooltips.
Reduced-motion preferences disable the animated background and transitions. Toasts and
busy states communicate long-running work; no chart library or frontend build step is
required.

The admin page adds:

- dataset registry with source, date span, mean demand and zero rate;
- drag-and-drop CSV upload with client-side extension checks;
- per-vaccine reset controls;
- audit-event table;
- runtime capability grid and optional-dependency flags;
- optional admin-token field stored in `sessionStorage` for the current browser session.

---

## Docker

Build and run with Compose:

```bash
docker compose up --build
```

The service listens on <http://127.0.0.1:8000> (override with `PORT`). The image:

- uses `python:3.11-slim` and installs `libgomp1` + `curl`;
- runs Gunicorn with 2 workers × 4 threads, a 180 s timeout and graceful shutdown;
- runs as an unprivileged `appuser` (UID 10001);
- persists uploads and the SQLite catalogue in the `vaccine-intelligence-data` volume;
- exposes a `/health` health check used by both Docker and Compose;
- caps memory at 2 GB in Compose.

Useful commands:

```bash
docker compose logs -f vaccine-intelligence
docker compose exec vaccine-intelligence python -m pytest -q
docker compose down            # keep the data volume
docker compose down -v         # delete the data volume
```

To protect the deployed admin console, create `.env` next to `docker-compose.yml`:

```dotenv
ADMIN_TOKEN=replace-with-a-long-random-token
SECRET_KEY=replace-with-a-long-random-value
```

---

## Testing

The suite uses a temporary data directory and never touches local artefacts.

```bash
python -m pytest -q
```

Coverage:

```bash
python -m pytest --cov=app --cov-report=term-missing
```

The tests cover:

- **metrics** — MAE, RMSE, MAPE, MCAPE zero-window skipping, histograms, quantiles, VaR;
- **schemas** — defaults, numeric coercion, every range boundary, cross-field rules;
- **services** — deterministic synthetic data, causal feature invariance under future
  edits, residual bootstrap reproducibility, forecast payload shape and bands, inventory
  identities (`ROP = DLT + SS`, `SS = e_p × LT`), Monte Carlo histogram totals, replay
  percentiles and FIFO ledger arithmetic;
- **HTTP** — pages, static assets, health, validation envelopes, 404 handling, all four
  analytical endpoints, admin token enforcement, CSV upload/reset/COVID-window rejection,
  cache `HIT`/`MISS` headers and hidden internal-error details.

The full suite runs in roughly one minute on a laptop with `MC_ITERATIONS=200` and
one tuning trial.

---

## Performance notes

Reference timings on a 4-core laptop (cold process, default four-vaccine catalogue):

| Operation | Configuration | Approximate time |
| --------- | ------------- | ---------------- |
| Forecast | 90 days, `auto`, 3 trials | ~13 s cold; ~3.5 s for a cached LightGBM rerun |
| Inventory | 90 days, 8000 MC iterations | ~1.3 s after the forecast artefact exists |
| Compare | four vaccines, LightGBM, 2 trials | ~25 s cold |
| Replay | 180 days, three percentiles | ~4–25 s depending on the vaccine |

Tuning is the dominant cost. The search runs on the most recent 600 training rows, uses
`tree_method="hist"` with `max_bin=32` for XGBoost, restricts estimators to 120–280 and
keeps `N_JOBS=4` to avoid thread oversubscription. Compare runs vaccines sequentially for
the same reason. Raise `OPTUNA_TRIALS` and `MC_ITERATIONS` for final research runs; lower
them for interactive demos.

---

## Troubleshooting

**`libgomp.so.1: cannot open shared object file` (Linux)**
Install the OpenMP runtime: `apt-get install libgomp1` (already included in the Docker image).

**Optuna import fails**
The application automatically falls back to a seeded random search and reports the tuning
method in the response. Install Optuna with `pip install optuna` to restore TPE search.

**Admin endpoints return 401**
`ADMIN_TOKEN` is set. Enter the same value in the admin console or send
`X-Admin-Token: <token>`.

**The first request is slow**
Warm-up is expected: the first forecast generates data, engineers features, tunes two
backends and fits the final models. Subsequent identical requests are cached for 300 s and
reuse in-process model artefacts.

**Charts appear blank after hiding a panel**
Call `redraw(canvas)` from `core/charts.js` when a hidden container becomes visible, or
allow one animation frame for layout to settle.

**Port already in use**
Set `PORT=5055` (development) or `PORT=8080 docker compose up` (container).

---

## Reproducibility and limitations

- Synthetic series, tuning search and Monte Carlo draws use stable seeds derived from
  vaccine codes and the active dataset version.
- Model artefacts and HTTP responses are invalidated on upload, reset or explicit cache
  clear.
- The research results depend on the configured history window, tuning budget and Monte
  Carlo budget; report those values alongside any published comparison.
- Uploaded demand is confidential by nature. The platform stores it locally in `DATA_DIR`
  and never sends it to a third party.
- The framework supports operational planning; it does not replace clinical judgement,
  cold-chain verification or a certified site-specific safety review.

---

## Project notice

**A Data-Driven Framework for Vaccine Demand Forecasting and Inventory Simulation in a Hospital Travel Clinic**

IEEE Access · DOI 10.1109/ACCESS.2026.3685781

© 2026 IEEE Occupational Safety & AI Systems. All rights reserved. Certified site-specific safety review required. SCS104
