# Smart Agriculture — Taiwan

Weekly wholesale price forecasts and crop recommendations for Taiwanese
farmers, built as a complete MLOps system: open Taiwanese data → validated
features → tracked, gated LightGBM models → a REST API in Docker, retrained
every week by GitHub Actions. PlowPal, the document Q&A assistant, is served
by the same API.

**Read the full walkthrough: [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md)**. It
covers what every part does and why.

```
 MOA wholesale prices ─┐
 Open-Meteo weather ───┼─► ingest ─► validate + features ─► train ─► promote ─► Docker API
 SoilGrids soil ───────┘     (data/raw)   (data/processed)   (MLflow)  (gate)   /forecast /recommend /ask
                                   ▲                                                 │
                                   └──────── weekly retrain + monitoring ◄───────────┘
```

## Quick start (Windows PowerShell, macOS, Linux)

```powershell
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

python -m smart_agri pipeline     # download data, build features, train, promote, monitor (first run ~15 min)
python -m smart_agri serve        # API at http://127.0.0.1:8000/docs
```

Other commands: `python -m smart_agri --help`. Run the tests with `pytest`.
They use synthetic data and need no network.

| Command | What it does |
|---|---|
| `ingest` | Downloads or updates prices (MOA), weather (Open-Meteo) and soil (SoilGrids) |
| `prepare` | Checks data quality, then builds weekly features and county profiles |
| `train` | Trains LightGBM point and quantile models, scores them against baselines, logs to MLflow |
| `promote` | Promotes the newest model to production only if it passes the gate |
| `monitor` | Reports drift and recent performance |
| `serve` | Runs the FastAPI service |
| `rag-index` / `ask` | Builds the PlowPal index and asks PlowPal questions |
| `train-yield` | Trains the yield model once official yield tables are added |

MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, then open http://localhost:5000

Docker: `docker build -t smart-agri-api .` then `docker run -p 8000:8000 smart-agri-api`
(run the pipeline first; the image includes the promoted model).

## Layout

```
config.yaml            crops, counties, dates, model and gate settings: the single source of truth
smart_agri/
  data/                ingestion: moa_prices.py, weather.py, soil.py
  validation.py        data-quality gates
  features.py          weekly features (no look-ahead)
  prepare.py           stage runner: raw → processed, data version manifest
  train.py             training, baselines, MLflow tracking
  model_bundle.py      the deployable model format
  registry.py          promotion gate
  monitoring.py        drift (PSI) and live performance
  suitability.py       rule-based "can it grow here?" scoring
  yields.py            slot for MOA yearbook yield data
  rag.py               PlowPal (RAG over your PDFs)
  serving/             FastAPI app + schemas
tests/                 unit tests and an end-to-end test on synthetic data
.github/workflows/     ci.yml (tests + Docker smoke test), retrain.yml (weekly retraining)
legacy/                the original hackathon scripts and models, kept for reference
```

## Data sources

* Wholesale prices: Ministry of Agriculture open data, 農產品交易行情
  (FarmTransData), 2012 to today. Licensed under Taiwan's Open Government Data
  License.
* Weather: Open-Meteo historical archive (ERA5 reanalysis), CC BY 4.0.
* Soil: ISRIC SoilGrids 2.0, CC BY 4.0.

The suitability ranges in `config.yaml` are starter values and need an
agronomist's review. The API is decision support, not farming advice.
