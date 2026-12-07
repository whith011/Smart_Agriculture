"""FastAPI app.  Run:  uvicorn smart_agri.serving.app:app --port 8000
Interactive docs at http://localhost:8000/docs

Endpoints
    GET  /health              liveness + which model is loaded (for Docker/cloud health checks)
    GET  /model               model card: training periods, test metrics, data version
    GET  /crops, /counties    what the API knows about
    GET  /forecast            next-week price forecast for every crop
    GET  /forecast/{crop}     ... for one crop
    GET  /recommend?county=   rank crops for a county: suitability x price outlook
    POST /predict             what-if forecast from your own feature values
    POST /ask                 PlowPal question answering over your documents (RAG)
    POST /admin/reload        hot-swap to a newly promoted model (needs ADMIN_TOKEN)
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query

from smart_agri import __version__
from smart_agri.config import Config, load_config
from smart_agri.model_bundle import PriceModel
from smart_agri.serving import schemas as S
from smart_agri.suitability import score_all

log = logging.getLogger("smart_agri.api")


class State:
    cfg: Config
    model: PriceModel | None = None
    latest: pd.DataFrame | None = None
    weekly: pd.DataFrame | None = None
    profiles: pd.DataFrame | None = None
    forecasts: dict[str, S.Forecast] = {}


state = State()


def load_state(cfg: Config | None = None) -> None:
    state.cfg = cfg or load_config()
    processed = state.cfg.processed_dir
    try:
        state.model = PriceModel(state.cfg.production_dir)
        state.latest = pd.read_parquet(processed / "latest.parquet")
        state.weekly = pd.read_parquet(processed / "weekly_prices.parquet")
        state.profiles = pd.read_parquet(processed / "county_profiles.parquet").set_index("county")
        state.forecasts = _compute_forecasts()
        log.info("loaded model %s; data up to %s", state.model.run_id, state.latest["week"].max().date())
    except FileNotFoundError as e:
        state.model = None
        log.error("model or data missing (%s) - run the pipeline, then restart or POST /admin/reload", e)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_state()
    yield


app = FastAPI(
    title="Smart Agriculture Taiwan API",
    version=__version__,
    description="Wholesale price forecasts and crop recommendations for Taiwan, plus PlowPal document Q&A.",
    lifespan=lifespan,
)


def _require_model() -> PriceModel:
    if state.model is None:
        raise HTTPException(503, "no production model loaded - run the pipeline first")
    return state.model


def _compute_forecasts() -> dict[str, S.Forecast]:
    model, latest, cfg = state.model, state.latest, state.cfg
    pred = model.predict(latest)
    newest = latest["week"].max()
    out = {}
    for i, row in latest.iterrows():
        crop = cfg.crops.get(str(row["crop"]))
        if crop is None:
            continue
        p = pred.loc[i]
        out[crop.id] = S.Forecast(
            crop=crop.id, name_en=crop.name_en,
            based_on_week=row["week"].date(),
            target_week=(row["week"] + pd.Timedelta(weeks=model.meta["horizon_weeks"])).date(),
            last_price=round(float(row["price"]), 2),
            forecast_price=round(float(p["forecast_price"]), 2),
            low_price=round(float(p["low_price"]), 2),
            high_price=round(float(p["high_price"]), 2),
            change_pct=round(100 * (float(p["forecast_price"]) / float(row["price"]) - 1), 1),
            stale=bool((newest - row["week"]).days > 14),
        )
    return out


def _log_prediction(kind: str, payload: dict) -> None:
    """Append every served prediction to a JSONL file: the audit trail that
    monitoring compares with what actually happened."""
    path = state.cfg.data_dir / "predictions" / f"{datetime.now(timezone.utc):%Y-%m}.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "kind": kind,
                                "model": state.model.run_id if state.model else None, **payload},
                               default=str, ensure_ascii=False) + "\n")
    except OSError as e:  # read-only container filesystem etc. - never fail a request over logging
        log.warning("could not log prediction: %s", e)


@app.get("/health", response_model=S.Health)
def health():
    return S.Health(
        status="ok" if state.model else "degraded",
        model_loaded=state.model is not None,
        model_id=state.model.run_id if state.model else None,
        data_as_of=state.latest["week"].max().date() if state.latest is not None and state.model else None,
    )


@app.get("/model")
def model_card():
    meta = _require_model().meta
    keys = ["run_id", "mlflow_run_id", "trained_at", "horizon_weeks", "periods", "data_version", "metrics", "per_crop",
            "features", "quantiles"]
    return {k: meta.get(k) for k in keys}


@app.get("/crops", response_model=list[S.CropInfo])
def crops():
    return [S.CropInfo(id=c.id, name_en=c.name_en, moa_name=c.moa_name, producing_counties=c.producing_counties)
            for c in state.cfg.crops.values()]


@app.get("/counties", response_model=list[S.CountyInfo])
def counties():
    return [S.CountyInfo(**vars(c)) for c in state.cfg.counties.values()]


@app.get("/forecast", response_model=list[S.Forecast])
def forecast_all():
    _require_model()
    _log_prediction("forecast_all", {"crops": list(state.forecasts)})
    return list(state.forecasts.values())


@app.get("/forecast/{crop}", response_model=S.Forecast)
def forecast(crop: str):
    _require_model()
    if crop not in state.forecasts:
        raise HTTPException(404, f"unknown crop {crop!r}; see /crops")
    f = state.forecasts[crop]
    _log_prediction("forecast", f.model_dump())
    return f


def _price_index(crop: str, f: S.Forecast) -> float | None:
    """Forecast vs the median price for the same weeks-of-year over the last 3 years."""
    w = state.weekly[(state.weekly["crop"] == crop) & state.weekly["price"].notna()]
    target = pd.Timestamp(f.target_week)
    recent = w[w["week"] >= target - pd.Timedelta(weeks=156)]
    woy = recent["week"].dt.isocalendar().week
    t = target.isocalendar().week
    same_season = recent[(abs(woy - t) <= 2) | (abs(woy - t) >= 50)]
    if same_season.empty:
        return None
    return round(f.forecast_price / float(same_season["price"].median()), 2)


@app.get("/recommend", response_model=S.RecommendResponse)
def recommend(
    county: str = Query(..., description="County id, see /counties"),
    ph: float | None = Query(None, ge=3, le=10, description="Your measured soil pH (overrides the SoilGrids estimate)"),
):
    _require_model()
    if county not in state.cfg.counties or county not in state.profiles.index:
        raise HTTPException(404, f"unknown county {county!r}; see /counties")
    suit = score_all(state.profiles.loc[county], state.cfg, ph)
    recs = []
    for cid, s in suit.items():
        f = state.forecasts.get(cid)
        idx = _price_index(cid, f) if f and not f.stale else None
        recs.append((cid, s, f, idx))
    # Can it grow here first, then is the price outlook good.
    recs.sort(key=lambda r: (-(r[1]["score"] or 0), -(r[3] if r[3] is not None else 0)))
    result = S.RecommendResponse(
        county=S.CountyInfo(**vars(state.cfg.counties[county])),
        note=("Suitability uses starter agronomic ranges and SoilGrids soil estimates; price_index compares the "
              "forecast with recent years. Decision support only - confirm with a soil test and your local "
              "agricultural extension station."),
        recommendations=[
            S.Recommendation(rank=i + 1, crop=cid, name_en=state.cfg.crops[cid].name_en,
                             suitability=S.SuitabilityDetail(**s), price_index=idx, forecast=f)
            for i, (cid, s, f, idx) in enumerate(recs)
        ],
    )
    _log_prediction("recommend", {"county": county, "ph": ph, "top": [r.crop for r in result.recommendations[:3]]})
    return result


@app.post("/predict", response_model=S.PredictResponse)
def predict(req: S.PredictRequest):
    model = _require_model()
    if req.crop not in state.cfg.crops:
        raise HTTPException(404, f"unknown crop {req.crop!r}")
    unknown = set(req.features) - set(model.features)
    if unknown:
        raise HTTPException(422, f"unknown features {sorted(unknown)}; expected a subset of {model.features}")
    row = {f: np.nan for f in model.features} | {k: (np.nan if v is None else v) for k, v in req.features.items()}
    row.update(crop=req.crop, price=req.price)
    row.setdefault("log_price", np.log(req.price))
    if pd.isna(row["log_price"]):
        row["log_price"] = np.log(req.price)
    p = model.predict(pd.DataFrame([row])).iloc[0]
    res = S.PredictResponse(crop=req.crop, forecast_price=round(float(p["forecast_price"]), 2),
                            low_price=round(float(p["low_price"]), 2), high_price=round(float(p["high_price"]), 2),
                            model_id=model.run_id)
    _log_prediction("predict", {"request": req.model_dump(), "response": res.model_dump()})
    return res


@app.post("/ask", response_model=S.AskResponse)
def ask(req: S.AskRequest):
    from smart_agri.rag import RagUnavailable, answer

    try:
        return S.AskResponse(**answer(state.cfg, req.question))
    except RagUnavailable as e:
        raise HTTPException(503, str(e)) from e


@app.post("/admin/reload", response_model=S.Health)
def reload(x_admin_token: str | None = Header(None)):
    token = os.environ.get("ADMIN_TOKEN")
    if not token:
        raise HTTPException(404, "not enabled (set ADMIN_TOKEN)")
    if x_admin_token != token:
        raise HTTPException(401, "bad admin token")
    load_state(state.cfg)
    return health()
