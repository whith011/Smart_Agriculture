"""Stage 2: validate raw data and build the processed tables.

Outputs (data/processed/):
    features.parquet         one row per crop-week, model input + target
    weekly_prices.parquet    weekly price/volume per crop (API price history)
    latest.parquet           newest week per crop (what the API forecasts from)
    county_profiles.parquet  soil + climate normals per county (suitability)
    manifest.json            hashes of the raw files = the data version
    validation_report.json   data quality issues found
"""

from __future__ import annotations

import hashlib
import json
import logging

import pandas as pd

from smart_agri import features as F
from smart_agri import validation as V
from smart_agri.config import Config
from smart_agri.data.moa_prices import load_prices
from smart_agri.data.soil import load_soil
from smart_agri.data.weather import load_weather
from smart_agri.suitability import county_profiles

log = logging.getLogger(__name__)


def data_manifest(cfg: Config) -> dict:
    """Content hash of every raw file. Same hash = same data = reproducible run."""
    files = {}
    for path in sorted(cfg.raw_dir.rglob("*.parquet")):
        files[path.relative_to(cfg.raw_dir).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    version = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:12]
    return {"data_version": version, "files": files}


def prepare(cfg: Config) -> dict:
    prices, weather, soil = load_prices(cfg), load_weather(cfg), load_soil(cfg)
    issues = V.check_prices(prices, cfg) + V.check_weather(weather, cfg) + V.check_soil(soil, cfg)

    wp = F.weekly_prices(prices, as_of=pd.Timestamp(cfg.end_date))
    ww = F.weekly_weather(weather, cfg)
    feats = F.build_features(wp, ww, cfg)
    issues += V.check_features(feats, F.FEATURES)

    out = cfg.processed_dir
    out.mkdir(parents=True, exist_ok=True)
    V.report(issues, out / "validation_report.json")  # raises on errors, before anything is overwritten

    feats.to_parquet(out / "features.parquet", index=False)
    wp.to_parquet(out / "weekly_prices.parquet", index=False)
    F.latest_rows(feats).to_parquet(out / "latest.parquet", index=False)
    county_profiles(weather, soil).to_parquet(out / "county_profiles.parquet", index=False)
    manifest = data_manifest(cfg)
    manifest.update(
        rows={"prices": len(prices), "weather": len(weather), "features": len(feats)},
        weeks={"first": str(feats["week"].min().date()), "last": str(feats["week"].max().date())},
        warnings=len(issues),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("prepared %d feature rows, data version %s, %d warnings", len(feats), manifest["data_version"], len(issues))
    return manifest


def load_features(cfg: Config) -> pd.DataFrame:
    path = cfg.processed_dir / "features.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python -m smart_agri prepare` first")
    df = pd.read_parquet(path)
    df["crop"] = pd.Categorical(df["crop"].astype(str), categories=list(cfg.crops))
    return df
