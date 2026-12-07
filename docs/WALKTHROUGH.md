# Smart Agriculture Taiwan: the complete walkthrough

This guide follows the project from raw data to a deployed, self-retraining
API. For every stage it explains **what** the code does, **why** it is done
that way, and **where** to find it. Read it top to bottom once, then use it as
a reference.

**Contents**
1. [The problem and the system](#1-the-problem-and-the-system)
2. [Getting started](#2-getting-started)
3. [Stage 1: Data ingestion](#3-stage-1-data-ingestion)
4. [Stage 2: Validation and feature engineering](#4-stage-2-validation-and-feature-engineering)
5. [Stage 3: Model training and evaluation](#5-stage-3-model-training-and-evaluation)
6. [Stage 4: Experiment tracking, registry and promotion](#6-stage-4-experiment-tracking-registry-and-promotion)
7. [Stage 5: The REST API](#7-stage-5-the-rest-api)
8. [Stage 6: Packaging with Docker and deploying](#8-stage-6-packaging-with-docker-and-deploying)
9. [Stage 7: CI/CD and continuous training](#9-stage-7-cicd-and-continuous-training)
10. [Stage 8: Monitoring](#10-stage-8-monitoring)
11. [PlowPal: document Q&A with RAG](#11-plowpal-document-qa-with-rag)
12. [Crop recommendations](#12-crop-recommendations)
13. [Adding Taiwan yield data](#13-adding-taiwan-yield-data)
14. [What changed from the hackathon code](#14-what-changed-from-the-hackathon-code)
15. [Limitations and next steps](#15-limitations-and-next-steps)
16. [Glossary](#16-glossary)

---

## 1. The problem and the system

Taiwanese vegetable and fruit prices swing hard from week to week. Typhoons,
the plum rains and cold snaps hit supply, and the wholesale markets (台北一,
台北二, 台中, 高雄 …) pass that straight through to price. A farmer deciding
what to plant, or when to harvest and ship, faces two questions:

1. **Can this crop grow well here?** That depends on soil and climate.
2. **Will it be worth much when I sell?** That depends on the price outlook.

The original hackathon code tried to answer (1) with an Indian Kaggle dataset.
This version answers both questions with **open Taiwanese data**. It is also
built the way production ML systems are built, so the model keeps working
after the demo.

```mermaid
flowchart LR
    subgraph Sources["Open data sources"]
        MOA["MOA wholesale prices<br/>農產品交易行情 (2012 to now)"]
        OM["Open-Meteo weather<br/>14 farming counties"]
        SG["ISRIC SoilGrids<br/>topsoil per county"]
    end
    subgraph Pipeline["Pipeline: python -m smart_agri pipeline"]
        I[ingest] --> V[validate + features] --> T[train + evaluate] --> P{promotion gate}
    end
    MOA & OM & SG --> I
    T -. params, metrics, model .-> ML[(MLflow)]
    P -- passes --> PR[models/production]
    PR --> D[Docker image] --> API["FastAPI<br/>/forecast /recommend /ask"]
    API -. prediction log .-> MON[monitoring]
    MON -. drift / decay .-> I
```

**MLOps** is the discipline of making this loop reliable: data is versioned,
experiments are recorded, models are released only when they pass a test,
deployment is automated, and the live model is watched. Each stage below covers
one part of that loop.

| Stage | Command | Code | Output |
|---|---|---|---|
| Ingest | `ingest` | `smart_agri/data/` | `data/raw/` |
| Validate + features | `prepare` | `validation.py`, `features.py`, `prepare.py` | `data/processed/` |
| Train + evaluate | `train` | `train.py`, `model_bundle.py` | `models/candidates/<id>/`, MLflow run |
| Promote | `promote` | `registry.py` | `models/production/` |
| Serve | `serve` | `serving/app.py` | REST API on :8000 |
| Package | `docker build` | `Dockerfile` | container image |
| Automate | GitHub Actions | `.github/workflows/` | tested code, weekly retrained image |
| Monitor | `monitor` | `monitoring.py` | `monitoring_report.json` |

Everything configurable lives in **`config.yaml`**: crops, counties, dates,
model settings and gate thresholds. Adding a crop is one block of YAML, not a
code change.

---

## 2. Getting started

```powershell
git clone https://github.com/whith011/Smart_Agriculture.git
cd Smart_Agriculture
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                             # ~1 minute, synthetic data, no internet needed
python -m smart_agri pipeline      # real data: first run ~15-30 min, later runs ~2 min
python -m smart_agri serve         # open http://127.0.0.1:8000/docs
```

**Why a virtual environment?** It keeps this project's library versions apart
from other projects on your machine. **Why several requirements files?**
The API container only needs `requirements-serve.txt`. Training adds MLflow and
scikit-learn (`requirements.txt`), PlowPal adds LangChain (`requirements-rag.txt`),
and developers add test tools (`requirements-dev.txt`). Smaller installs build
faster and expose less to attack.

---

## 3. Stage 1: Data ingestion

**Code:** `smart_agri/data/moa_prices.py`, `weather.py`, `soil.py` · **Run:** `python -m smart_agri ingest`

### 3.1 Sources and why we chose them

| Data | Source | Why this one | Key? |
|---|---|---|---|
| Daily wholesale price and volume per crop per market | **Ministry of Agriculture (農業部) open data**, `FarmTransData` | The official record of Taiwan's wholesale fruit and vegetable markets, daily since about 2012 | No |
| Daily weather (temperature, rain, humidity, sunshine, wind) | **Open-Meteo historical archive** (ERA5 reanalysis) | Gap-free series at any coordinate, free, no registration, so anyone can reproduce the pipeline | No |
| Topsoil (pH, nitrogen, organic carbon, clay, sand, CEC) | **ISRIC SoilGrids 2.0** | 250 m soil maps that cover all of Taiwan through one API | No |

**Taiwan-specific alternatives we did not use, and why.**
- *Central Weather Administration (CWA, 中央氣象署) open data* is excellent, but
  it needs a registered API key and is station-based, which leaves gaps. Swap
  it in later by rewriting `weather.fetch_daily()` to return the same columns.
- *TARI soil database (農業試驗所)* is more detailed than SoilGrids, but has no
  open API. A farmer's own soil test beats both, which is why `/recommend`
  accepts a measured pH.
- *Per-crop, per-county yields* are only in the MOA statistics yearbook, with no
  API. See [section 13](#13-adding-taiwan-yield-data).

### 3.2 Things we learned about the MOA API (and how the code handles them)

| Quirk | Handling |
|---|---|
| Dates use the **ROC (Minguo) calendar with dots**: 2024-01-02 is `113.01.02`. Other formats silently return `[]` | `to_roc()` / `parse_roc()`, which also accepts `1130102` because the feed uses both |
| A call returns at most **10,000 rows**; beyond that you get an `errMsg` row instead of data | `fetch_range()` downloads in 365-day windows and **halves any window** that hits the cap |
| `Crop=甘藍` is a **substring** filter that also returns 球莖甘藍 (kohlrabi) | We filter to the exact variety name (`甘藍-初秋`) afterwards |
| Closed-market days are rows named `休市` with zero prices | Dropped, together with zero price or volume rows |
| Two different markets can share a code (`800` is both 高雄市場 and 高雄市) | The de-duplication key includes the market name |

Each crop needs about 10 API calls for 15 years. One call per day for all
crops would mean ~5,000 calls.

### 3.3 Incremental, polite, repeatable

- **Incremental:** each run downloads only from the newest stored date minus
  21 days (`refresh_overlap_days`), so late corrections are picked up. The
  first run takes minutes; later runs take seconds.
- **Polite:** one HTTP session with automatic retries and exponential back-off
  (`data/http.py`), a pause between calls, and SoilGrids' ~5-requests-per-minute
  limit respected.
- **Raw data is kept as downloaded** in `data/raw/` (Parquet). Cleaning happens
  later, so we can always go back to what the source said.

**Why Parquet rather than CSV?** It is typed (dates stay dates), compressed
(about 10x smaller) and much faster to read.

**Weather location.** For each crop, weather comes from its main producing
counties (cabbage: Yunlin, Changhua; banana: Pingtung, Kaohsiung; and so on,
see `config.yaml`). Each county is represented by one point on its lowland
farmland. SoilGrids leaves towns blank, so `soil.py` steps outwards ~2–4 km
until it finds soil, and records where it read.

---

## 4. Stage 2: Validation and feature engineering

**Code:** `validation.py`, `features.py`, `prepare.py` · **Run:** `python -m smart_agri prepare`

### 4.1 Data quality gates

Bad data quietly produces a bad model, so `validation.py` checks the data
before training. **Errors stop the pipeline. Warnings are written to
`data/processed/validation_report.json`, logged to MLflow, and do not stop it.**

| Check | Level | Example of what it catches |
|---|---|---|
| Required columns present, prices and volumes positive | error | an API format change |
| Newest trade within 21 days | warning | a crop out of season, or ingestion silently failing |
| Share of prices above 20× the crop median | warning | a decimal-point error in the source |
| Missing weather days, null rain or temperature | warning | an API outage |
| Temperature outside −15…45 °C, negative rain | error | corrupt data |
| Soil pH outside 3…10 | error | a unit mistake (pH×10) |
| Fewer than 2 years of priced weeks for a crop | warning | too little history to learn from |

### 4.2 From daily rows to weekly features

The unit of prediction is **one crop in one week (Monday–Sunday)**:
- **Weekly** because daily prices are noisy (holidays, single bad lots) and
  farmers plan by the week.
- **Volume-weighted average across all markets** (Σ price × kg / Σ kg), so a
  tiny lot at a strange price can't move the number.
- **The current, incomplete week is dropped.** Two days of trading is not a week.

Every row describes what was **known at the end of week t**. The target is the
change in price from week t to week t+1:

$$\text{target} = \ln(p_{t+1}) - \ln(p_t)$$

**Why a log change rather than the price itself?** Cabbage sells at NT$15/kg
and guava at NT$40/kg. A log change puts them on the same scale (+0.10 is
about +10% for any crop), so **one model can learn from all eight crops at
once** and pass patterns between them.

| Feature | Meaning | Why it helps |
|---|---|---|
| `log_price` | This week's price level | Very high prices tend to fall back |
| `ret_1w`, `ret_4w` | Change vs 1 and 4 weeks ago | Momentum |
| `dev_ma4`, `dev_ma12` | Distance from 4- and 12-week averages | Mean reversion |
| `dev_last_year` | vs the same week last year | Seasonality |
| `log_volume`, `vol_dev_ma4`, `vol_dev_last_year` | Kilograms arriving vs normal | **Supply**: a glut pushes prices down |
| `n_markets` | Number of markets that traded it | How widely it is supplied |
| `week_sin`, `week_cos` | Week of the year as a point on a circle | Week 52 sits next to week 1 |
| `rain_1w`, `rain_4w` | Rain in producing counties | Waterlogging, disease, harvest delays |
| `rain_max_day_2w`, `wind_max_2w` | Heaviest day of rain and strongest wind | **Typhoon** proxies, the classic cause of price spikes |
| `temp_4w`, `humidity_4w`, `radiation_4w` | Growing conditions | Warm, sunny weeks bring harvests forward |
| `crop` | Which crop (categorical) | Lets the model learn crop-specific behaviour |

### 4.3 No looking into the future (leakage)

The most common way to fool yourself in forecasting is a feature that
accidentally contains the future. Every feature uses only `shift(≥0)` and
backward-looking rolling windows. **`tests/test_features.py` proves it**: it
multiplies every price after a cutoff date by 5, rebuilds the features, and
checks that no feature before the cutoff changed.

### 4.4 Data versioning

`prepare` writes `data/processed/manifest.json` containing a SHA-256 hash of
every raw file plus a short **data version** (e.g. `3f9c0a1b2c4d`). The data
version is stored in every trained model and MLflow run, so you can always
answer "which data trained the model that's live right now?". If the team
outgrows this, [DVC](https://dvc.org) is the standard next step: it stores the
raw files in S3, GCS or Azure, tied to git commits.

---

## 5. Stage 3: Model training and evaluation

**Code:** `train.py`, `model_bundle.py` · **Run:** `python -m smart_agri train`

### 5.1 Why LightGBM

Gradient-boosted trees are the strongest general-purpose method for tabular
data of this size (tens of thousands of rows). They handle missing values
natively (a crop out of season, a missing week), capture non-linear effects
such as "rain only matters above ~150 mm", train in seconds on a laptop, and
can be explained through feature importance. The original project already used
LightGBM, so the team knows it.

### 5.2 Splitting by time, never randomly

```
2012 ───────────── train ───────────── 2022 │ 2023  validation │ 2024 ── test ── now
                                            ▲ choose number of trees     ▲ final, untouched score
```

A random split would let the model learn from 2025 to "predict" 2019, which
is impossible in real life and makes the score look better than it is. We
train on the past, tune on the next year, and score on the most recent period.
That is exactly how the model is used. A row joins a period only if its
**target** week is also in that period, so no label leaks across the boundary.

Steps:
1. Train on *train* with early stopping on *validation*. This picks the number
   of trees and stops before the model overfits.
2. **Refit on train + validation** with that number of trees, so the most
   recent data is used.
3. Score once on *test*.

### 5.3 Baselines: is the model worth it?

A forecast is only useful if it beats something trivial:
- **Naive:** next week's price = this week's price. It is surprisingly hard to
  beat for prices.
- **Seasonal:** next week's price = the same week last year.

The headline number is **skill vs naive = 1 − MAE_model / MAE_naive**. For
example, 0.10 means 10% smaller errors than "no change". The promotion gate
requires skill above 0.

### 5.4 Uncertainty: an 80% prediction interval

Two extra LightGBM models are trained with a **quantile loss** at the 10th and
90th percentiles. The API returns `low_price` and `high_price` along with the
forecast, and the training report checks the **coverage**: what share of real
test prices actually fell inside the interval. It should be close to 80%. A
range is more honest, and more useful to a farmer, than a single number.

Quantile models tend to be over-confident: on the first real run the raw
interval caught only 72% of test prices. `calibrate_interval()` fixes this in
the style of split-conformal prediction. On the validation year, which the
models did not train on, it finds the smallest factor that widens the interval
enough to reach 80% coverage (×1.10 on this run). It stores that factor in the
bundle, and the API applies it to every forecast.

### 5.5 Results on real data

First full run, 6 December 2026, data version `42796d7b73ec`: 779 weeks per
crop (Dec 2011 – Nov 2026), 6,232 crop-weeks in total. Train: 4,592 rows up to
Dec 2022. Validation: 408 rows (2023). **Test: 1,208 rows, Jan 2024 – Nov 2026,
never seen during training or tuning.** MAE is in NT$/kg.

| Crop | MOA name | Model MAE | Naive MAE | Seasonal MAE | Skill vs naive | 80% range coverage |
|---|---|---:|---:|---:|---:|---:|
| Guava (Pearl) | 番石榴-珍珠芭 | 4.29 | 4.98 | 24.64 | +13.8% | 81% |
| Banana | 香蕉 | 2.86 | 3.25 | 20.60 | +12.2% | 76% |
| Tomato (beefsteak) | 番茄-牛番茄 | 8.74 | 9.70 | 27.46 | +9.9% | 68% |
| Cabbage (early autumn type) | 甘藍-初秋 | 2.43 | 2.67 | 8.40 | +9.0% | 77% |
| Green onion | 青蔥-粉蔥 | 9.01 | 9.83 | 42.64 | +8.4% | 79% |
| Papaya (net-house, red flesh) | 木瓜-網室紅肉 | 3.74 | 3.94 | 13.38 | +5.1% | 88% |
| Carrot (washed) | 胡蘿蔔-清洗 | 1.10 | 1.12 | 5.54 | +2.3% | 65% |
| Pineapple (Tainung No.17) | 鳳梨-金鑽鳳梨 | 2.03 | 2.04 | 6.68 | +0.5% | 77% |
| **All crops** | | **4.27** | **4.69** | **18.67** | **+8.9%** | **77%** |

How to read this:
- **The model beats "no change" for all eight crops**, by 8.9% overall (MAPE
  9.3% vs 10.4%). That is a solid but realistic result. Next week's price is
  mostly this week's price, and a model claiming 50% gains on this task would
  almost certainly be leaking the future.
- **The gains are largest where supply moves in pulses**: guava, banana,
  tomato, cabbage. Pineapple and carrot are steadier, or sold from storage, and
  "no change" is already hard to beat there. The promotion gate is applied to
  the overall score, so a weak crop can't block a model that helps the others,
  but per-crop skill is logged in MLflow so it can be watched.
- **"Same week last year" is a poor guide** (MAE 18.7): year-to-year swings
  in Taiwan's vegetable market are far bigger than week-to-week ones.
- **The interval** covered 77% of test prices against a nominal 80%. Without
  calibration it was 72% (see 5.4); tomato and carrot remain under-covered.
- **Most useful features** (LightGBM gain): last week's change (`ret_1w`),
  price level, supply surge vs the 4-week average (`vol_dev_ma4`), position vs
  the same week last year, this week's rain in the producing counties, and
  supply vs last year. Momentum, mean reversion, supply and weather all
  contribute, as agronomic intuition suggests.

### 5.6 The model bundle

`models/candidates/<run id>/` holds everything needed to make a forecast:
`point.txt`, `q10.txt` and `q90.txt` (LightGBM models), `metadata.json`
(features, crops, horizon, training periods, metrics, data version, MLflow run
id), `per_crop_metrics.csv` and `feature_importance.csv`. The API loads this
folder with only LightGBM and pandas. **Serving never imports training code or
MLflow**, which keeps the container small and its behaviour predictable.

---

## 6. Stage 4: Experiment tracking, registry and promotion

**Code:** `train.py` (`_log_mlflow`), `registry.py` · **Run:** `python -m smart_agri promote`

### 6.1 MLflow: a lab notebook that writes itself

Every training run records:
- **Parameters:** LightGBM settings, best number of trees, split dates, horizon.
- **Metrics:** MAE, MAPE, skill, interval coverage, and the same per crop.
- **Tags:** the data version and bundle id.
- **Artifacts:** the bundle, per-crop metrics, feature importance, the data
  manifest and the validation report.
- **A registered model version** of `taiwan-price-forecaster`.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db     # then open http://localhost:5000
```

You can compare runs side by side, sort by `skill_vs_naive`, and download any
past model. For a team, run an MLflow server (or Databricks, or SageMaker) and
set `MLFLOW_TRACKING_URI`. Set `mlflow.artifact_location` to S3, GCS or Azure
Blob storage.

### 6.2 The promotion gate

A new model replaces production **only if a rule says so**:

1. It beats the naive forecast by at least `promotion.min_skill` (default 2%).
2. On **the same, current test weeks**, its MAE is no more than
   `promotion.tolerance` (1%) worse than the current production model. The
   production model is re-scored on today's data, so the comparison is fair.

When both hold, the bundle is copied into `models/production/` in one atomic
step (the API never sees half a model), and the MLflow model version gets the
alias **`production`**. Every decision, promoted or not, is appended with its
reasons to `models/promotion_log.jsonl`. That file is your audit trail.
`--force` exists for emergencies and is recorded as forced.

---

## 7. Stage 5: The REST API

**Code:** `smart_agri/serving/app.py`, `schemas.py` · **Run:** `python -m smart_agri serve`

### 7.1 What a REST API is and why we use one

A REST API exposes the model over HTTP. Any client (a mobile app, a LINE bot,
a web dashboard, a spreadsheet, another team's service) sends a request such as
`GET /forecast/cabbage` and receives JSON back. It doesn't need Python or the
model files. **FastAPI** checks every request and response against the
**Pydantic** schemas in `schemas.py`, and generates interactive documentation
at `/docs` automatically.

### 7.2 Endpoints

| Method | Path | What it returns |
|---|---|---|
| GET | `/health` | `ok` plus the loaded model id and data date (for Docker and cloud health checks) |
| GET | `/model` | Model card: training periods, test metrics, per-crop metrics, data version |
| GET | `/crops`, `/counties` | What the API knows about |
| GET | `/forecast` | Next-week forecast and 80% interval for every crop |
| GET | `/forecast/{crop}` | The same for one crop |
| GET | `/recommend?county=yunlin&ph=6.2` | Crops ranked for a county by suitability, then price outlook ([section 12](#12-crop-recommendations)) |
| POST | `/predict` | What-if: a forecast from your own feature values |
| POST | `/ask` | PlowPal answers from your documents ([section 11](#11-plowpal-document-qa-with-rag)) |
| POST | `/admin/reload` | Loads a newly promoted model without a restart (needs the `X-Admin-Token` header; disabled unless `ADMIN_TOKEN` is set) |

Examples (PowerShell):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/forecast/cabbage
Invoke-RestMethod "http://127.0.0.1:8000/recommend?county=pingtung"
Invoke-RestMethod -Method Post http://127.0.0.1:8000/predict -ContentType application/json `
  -Body '{"crop":"banana","price":30,"features":{"rain_max_day_2w":350,"wind_max_2w":90}}'
```

Example response from `/forecast/cabbage`:

```json
{
  "crop": "cabbage",
  "name_en": "Cabbage (early autumn type)",
  "unit": "NT$/kg (wholesale, volume-weighted across markets)",
  "based_on_week": "2026-11-23",
  "target_week": "2026-11-30",
  "last_price": 21.27,
  "forecast_price": 19.23,
  "low_price": 15.77,
  "high_price": 23.17,
  "change_pct": -9.6,
  "stale": false
}
```

### 7.3 Design decisions

- **Forecasts are computed once at start-up** from the latest complete week
  and cached. Requests are then instant, and every caller sees the same numbers.
- **Every prediction is logged** to `data/predictions/YYYY-MM.jsonl` with a
  timestamp and model id. That is the audit trail, and what you compare
  against reality later.
- **Clear failure modes:** 404 for an unknown crop or county, 422 for invalid
  input (FastAPI validates automatically), 503 when no model is loaded or
  PlowPal isn't set up, each with a message saying what to do.
- **A `stale` flag** marks crops that haven't traded in two weeks (out of
  season), so clients don't present an old forecast as new.

---

## 8. Stage 6: Packaging with Docker and deploying

**Code:** `Dockerfile`, `.dockerignore`, `docker-compose.yml`

### 8.1 What Docker is and why we use it

A Docker **image** packages the code, the exact library versions, the Python
runtime and the production model into one file. A **container** is a running
copy of it. "It works on my machine" becomes "it works everywhere", because the
image is the machine. The same image runs on a laptop, a server, or any cloud.

What our `Dockerfile` does, and why:
- **`python:3.12-slim`** base plus `libgomp1` (the OpenMP runtime LightGBM
  needs). Small image, quick to pull.
- **Dependencies are installed before the code is copied.** Docker caches that
  layer, so rebuilding after a code change takes seconds.
- **Only serving files go in** (`.dockerignore` allows a short list). No raw
  data, notebooks or secrets.
- **Runs as a non-root user**, so a compromised app can't take over the
  container.
- **`HEALTHCHECK`** calls `/health`, so Docker and cloud platforms restart an
  unhealthy container.
- **The model is baked into the image**, so each image tag is one exact
  model + code combination. Rolling back means running the previous tag. (The
  alternative is to download the model from the registry at start-up. That
  means fewer rebuilds, but more moving parts.)

```powershell
python -m smart_agri pipeline                 # produces models/production + data/processed
docker build -t smart-agri-api .
docker run -p 8000:8000 smart-agri-api
docker compose up --build                      # same thing, plus a prediction log volume
docker compose --profile rag up --build        # + Ollama for PlowPal
```

### 8.2 Deploying to the cloud

The image runs unchanged on any container platform. Push it to a registry, then
point a service at it.

| Platform | Outline |
|---|---|
| **AWS App Runner** (simplest on AWS) | `aws ecr create-repository --repository-name smart-agri-api` → `docker tag` / `docker push` to ECR → create an App Runner service from the image, port 8000, health check `/health` |
| **AWS ECS Fargate** | Same image in ECR. Task definition with port 8000 behind an Application Load Balancer. More control over scaling and networking |
| **Google Cloud Run** | `gcloud run deploy smart-agri-api --image REGION-docker.pkg.dev/PROJECT/REPO/smart-agri-api --port 8000` |
| **Azure Container Apps** | `az containerapp up --name smart-agri-api --image <registry>/smart-agri-api --target-port 8000` |
| **Any VM** | `docker run -d --restart unless-stopped -p 80:8000 ghcr.io/<owner>/smart_agriculture-api:latest` |

The retraining workflow already pushes images to **GitHub Container Registry**
(`ghcr.io/<owner>/<repo>-api`), so each of these can pull from there. Put the
`ADMIN_TOKEN` in the platform's secret store, never in the image.

---

## 9. Stage 7: CI/CD and continuous training

**Code:** `.github/workflows/ci.yml`, `retrain.yml`

```mermaid
flowchart LR
    subgraph CI["ci.yml: every push and pull request"]
        L[ruff lint] --> UT[pytest: unit tests and synthetic end-to-end] --> DB[docker build] --> ST[start container and call API]
    end
    subgraph CT["retrain.yml: every Monday 06:00 Taiwan time"]
        IN[ingest new week] --> PIPE[prepare, train, promote, monitor] --> G{promoted?}
        G -- yes --> PUSH[build and push image to ghcr.io]
        G -- no --> KEEP[keep current model, upload reports]
    end
```

- **CI (continuous integration):** no code reaches `main` without passing lint
  and the 27 tests. The tests include a full synthetic run (data → train →
  MLflow → promote → API), and a real Docker build with a container smoke test.
  The tests generate their own data, so CI never depends on a government API
  being up.
- **CT (continuous training):** every Monday morning, after the weekend's market
  data is published, the workflow downloads the new week, retrains, and runs
  the promotion gate. A new image is published **only if** the new model
  passed. Raw data is cached between runs (incremental downloads), the
  production model is kept as a workflow artifact, and reports (validation,
  monitoring, promotion log, MLflow DB) are uploaded each run.
- **CD (continuous delivery):** the image is tagged `latest` and with the run
  id. Point your cloud service at `latest` with auto-deploy (App Runner and
  Cloud Run support this), or promote tags by hand. Rolling back means
  deploying the previous tag.

**MLOps maturity:** this is roughly "level 1" in Google's terminology, an
automated training pipeline with continuous delivery of the model. The usual
next steps are a shared MLflow server, alerts sent to Slack or LINE, and
canary releases.

---

## 10. Stage 8: Monitoring

**Code:** `monitoring.py` · **Run:** `python -m smart_agri monitor` (also runs at the end of `pipeline`)

A model that was good at release can decay: buying patterns change, a new
variety appears, a market rule changes. Every week, monitoring checks:

1. **Data drift: do recent inputs look like the training data?**
   It uses the Population Stability Index (PSI) per feature. The last 12 weeks
   are compared with **the same weeks of the year in the training period**:
   comparing autumn with the whole year would flag every seasonal feature.
   < 0.1 is stable, 0.1–0.2 is worth watching, **> 0.2 raises an alert**. With
   only ~100 recent rows, the index uses fewer bins and smoothing, so an empty
   bin can't fake a shift. Calendar features are excluded.

   *What it found on the first run (Sep–Nov 2026 vs the same weeks in
   2012–2022):* real, explainable shifts. Prices are about 35% higher
   (inflation), more markets trade each crop (about 9 in 2012, 14 now), and
   autumn in the producing counties has been warmer (+1.2 °C), less humid and
   sunnier. The features built from relative changes (`ret_*`, `dev_*`) are
   stable (PSI < 0.1), which is why accuracy holds. That is a deliberate
   benefit of predicting changes rather than levels.
2. **Performance: is the model still useful?**
   Once the actual prices for recent forecasts are known, it recomputes MAE and
   skill vs naive. **Skill below 0 raises an alert.**
3. **Freshness:** it alerts if the newest data is more than 14 days old, which
   usually means ingestion has broken.

The report goes to `data/processed/monitoring_report.json`.
`monitor --fail-on-alert` exits with code 2, so a scheduler or CI job can
notify someone. The API's prediction log lets you audit exactly what each user
was told.

---

## 11. PlowPal: document Q&A with RAG

**Code:** `smart_agri/rag.py` · **Run:** `python -m smart_agri rag-index`, then `POST /ask`

The original `populate_database.py` / `query_data.py` are now one module served
by the same API.

**Retrieval-Augmented Generation (RAG)** works in three steps:
1. **Index:** split the PDFs in `data/documents/` into ~800-character chunks,
   turn each into a vector with an embedding model, and store the vectors in
   **Chroma** (a local vector database).
2. **Retrieve:** embed the question and fetch the 5 most similar chunks.
3. **Generate:** ask an LLM to answer **only from those chunks**, in the
   question's language (Traditional Chinese or English), and return the chunk
   ids as sources.

**Why RAG rather than just asking an LLM?** The answers are grounded in
documents you chose and can be checked against the cited source. You update its
knowledge by adding a PDF, not by retraining.

**Setup (local, free, private):**
```powershell
pip install -r requirements-rag.txt
# install Ollama from https://ollama.com, then:
ollama pull nomic-embed-text
ollama pull mistral
# put PDFs in data/documents/ (e.g. crop cultivation manuals from TARI and the district
# agricultural research and extension stations, MOA bulletins - check each document's licence)
python -m smart_agri rag-index
python -m smart_agri ask "甘藍適合什麼時候種植？"
```

To use AWS Bedrock embeddings instead (as the original code did), set
`rag.embeddings: bedrock` in `config.yaml` and install `langchain-aws`. Chunk
ids are stable (`file.pdf:page:n`), so re-indexing only adds new chunks. If
PlowPal isn't set up, `/ask` returns a 503 that says exactly what's missing,
and the rest of the API is unaffected.

---

## 12. Crop recommendations

`GET /recommend?county=<id>[&ph=<measured>]` combines two halves.

**"Can it grow here?": rule-based suitability (`suitability.py`)**
- Each crop has ranges in `config.yaml` for **season temperature**, **season
  rainfall** and **soil pH**, written `[absolute min, optimal min, optimal max,
  absolute max]` in the style of FAO ECOCROP.
- Each factor scores 0–1 on a trapezoid: 1 inside the optimal band, falling to
  0 at the absolute limits.
- The crop's score is its **lowest factor** (Liebig's law of the minimum: the
  scarcest resource limits growth), and the response names that limiting factor.
- Climate is the county's monthly normals from the weather archive over
  complete years. Soil comes from SoilGrids unless the farmer passes a
  **measured pH**, which overrides it.

*Why rules, not ML?* There is no open Taiwanese data on what grew well on which
field, so there is nothing to learn from. Rules are transparent and an
agronomist can correct them. **The ranges shipped are starter values and must be
reviewed by an agronomist (for example at TARI) before real use.**

**"Is it worth it?": the price outlook**
- `price_index` = the forecast price ÷ the median price for the same weeks of
  the year over the last 3 years. 1.0 is a normal season, 1.3 is unusually
  strong.

Crops are ranked by suitability first, then price index. Once yield data is
added (section 13), this becomes **expected revenue = yield × price**.

---

## 13. Adding Taiwan yield data

Yields per crop per county are published in the **MOA Agricultural Statistics
Yearbook (農業統計年報)** and the agricultural statistics query system, but we
found no open API for them. The pipeline has a slot ready (`yields.py`):

1. Export the harvested area and production tables per crop and county from the
   yearbook (Excel).
2. Save them as `data/external/taiwan_yields.csv` in this shape (convert ROC
   years: 111 → 2022; use the county and crop ids from `config.yaml`):
   ```
   year,county,crop,harvested_area_ha,production_t
   2022,yunlin,cabbage,5123.4,212345.0
   ```
3. Run `python -m smart_agri train-yield --file data/external/taiwan_yields.csv`.
   This trains a Random Forest on yield (t/ha) using that year's growing-season
   weather in the county plus its soil, tests it on the latest year, and
   compares it with each crop's historical average yield.

The code is already tested on synthetic data with exactly this shape
(`tests/test_yields.py`).

---

## 14. What changed from the hackathon code

| Hackathon code (`legacy/`) | Problem | Now |
|---|---|---|
| Data read from `C:/Users/…/Downloads/*.csv` | Nobody else could run it | Downloaded from public APIs; paths in `config.yaml` |
| Indian Kaggle datasets and IMD rainfall | Not about Taiwan | MOA prices, Taiwanese counties, Open-Meteo, SoilGrids |
| `df_filtered = …` overwritten on the next line | The crop filter was silently discarded | Rebuilt as one explicit feature table |
| Committed CSVs and pickles that didn't match the code | You couldn't tell which code made which model | Every model carries its data version, code version and MLflow run |
| `train_test_split` with a random split | Leaks the future into training | Time-based train / validation / test |
| No baseline | No way to tell whether the model helped | Naive and seasonal baselines, plus a skill score |
| Fuzzy matching of states to rainfall regions | Joined the wrong regions | Explicit producing counties per crop |
| `eval()` on strings; TensorFlow, Keras, SVR and others imported but unused | Unsafe; a heavy install | Removed; separate requirements per use |
| `FAOSTAT.py` called a `FaostatClient` that doesn't exist | It crashed | Replaced by working MOA ingestion |
| RAG scripts with an old copy of the code pasted in as a string | Hard to maintain | One `rag.py`, served as `/ask` |
| Pickled models | Pickle runs code when loaded, and breaks across versions | LightGBM text models plus JSON metadata |
| No tests | — | 27 tests, CI and a Docker smoke test |

---

## 15. Limitations and next steps

**Limitations, plainly:**
- **Wholesale ≠ farm-gate price.** Farmers receive less after transport and
  commissions.
- **ERA5 weather is about 25 km resolution.** It misses local microclimates and
  can under-estimate typhoon peak rain.
- **One weather point per county** stands in for the whole growing area.
- **The suitability ranges are starter values**, and SoilGrids soil is a model
  estimate, not a field sample.
- **The horizon is one week.** Planting decisions need months; see below.

**Next steps, roughly in order of value:**
1. Add the **yearbook yield data** (section 13), so recommendations become
   expected revenue.
2. **Longer horizons** (4, 8, 12 weeks: set `model.horizon_weeks` and train one
   model per horizon) for planting decisions.
3. Use **CWA station data** for producing townships, and typhoon track
   forecasts as a feature.
4. **Agronomist review** of the suitability ranges, and TARI soil data.
5. Run a **shared MLflow server** and send monitoring alerts to Slack or LINE.
6. A **LINE bot** front-end. Most Taiwanese farmers use LINE, and it would be a
   thin client of this API.

---

## 16. Glossary

| Term | Meaning |
|---|---|
| **MOA (農業部)** | Taiwan's Ministry of Agriculture (formerly the Council of Agriculture, 農委會) |
| **ROC / Minguo date** | Taiwanese calendar year = Gregorian − 1911 (2024 = 113) |
| **Feature** | An input column the model learns from |
| **Target / label** | What the model predicts (here: next week's log price change) |
| **Leakage** | When future information sneaks into training, making scores look better than reality |
| **Baseline** | A trivial forecast that a model must beat to be worth using |
| **MAE / MAPE** | Mean absolute error (NT$/kg) / mean absolute percentage error |
| **Skill** | 1 − MAE_model / MAE_baseline; above 0 means better than the baseline |
| **Quantile / prediction interval** | A range expected to contain the real value a stated share of the time (here 80%) |
| **Early stopping** | Stop adding trees when the validation error stops improving |
| **MLflow** | Open-source tool that records experiments and versions models |
| **Model registry / alias** | A catalogue of model versions; the alias `production` marks the live one |
| **Promotion gate** | The rule a new model must pass before replacing the live one |
| **REST API** | A web interface: clients send HTTP requests and receive JSON |
| **FastAPI / Pydantic** | Python web framework / data validation library used for the API |
| **Docker image / container** | A packaged app with its environment / a running instance of it |
| **CI / CD / CT** | Continuous integration (test every change) / delivery (ship automatically) / training (retrain automatically) |
| **Data drift / PSI** | Inputs changing over time / a score of how much a distribution has shifted |
| **RAG** | Retrieval-Augmented Generation: an LLM answering from retrieved documents |
| **Embedding** | A list of numbers representing the meaning of a text, so similar texts sit close together |
