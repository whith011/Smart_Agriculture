"""Slot for official Taiwanese yield data (not yet automated).

Per-crop, per-county yields are published in the MOA Agricultural Statistics
Yearbook (農業統計年報) but we found no open API for them. When you export the
tables, save one CSV in this exact shape and run
`python -m smart_agri train-yield --file data/external/taiwan_yields.csv`:

    year,county,crop,harvested_area_ha,production_t
    2022,yunlin,cabbage,5123.4,212345.0

* year       Gregorian year (convert ROC: 111 -> 2022)
* county     an id from config.yaml `counties` (yunlin, pingtung, ...)
* crop       an id from config.yaml `crops`
* harvested_area_ha, production_t  as in the yearbook (公頃 / 公噸)

The model then learns yield (t/ha) from that year's growing-season weather in
the county plus its soil, and /recommend can rank crops by expected revenue
(yield x forecast price) instead of suitability x price outlook.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from smart_agri.config import Config

log = logging.getLogger(__name__)
REQUIRED = ["year", "county", "crop", "harvested_area_ha", "production_t"]


def load_yields(path: Path, cfg: Config) -> pd.DataFrame:
    df = pd.read_csv(path)
    if missing := set(REQUIRED) - set(df.columns):
        raise ValueError(f"{path}: missing columns {sorted(missing)}; expected {REQUIRED}")
    bad_c = set(df["county"]) - set(cfg.counties)
    bad_k = set(df["crop"]) - set(cfg.crops)
    if bad_c or bad_k:
        raise ValueError(f"unknown counties {sorted(bad_c)} / crops {sorted(bad_k)} - use config.yaml ids")
    df = df[(df["harvested_area_ha"] > 0) & (df["production_t"] >= 0)].copy()
    df["yield_t_ha"] = df["production_t"] / df["harvested_area_ha"]
    return df


def yield_features(yields: pd.DataFrame, weather: pd.DataFrame, soil: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Growing-season weather of that year in that county + soil."""
    w = weather.copy()
    w["year"], w["month"] = w["date"].dt.year, w["date"].dt.month
    rows = []
    for r in yields.itertuples():
        months = cfg.crops[r.crop].season_months
        part = w[(w["county"] == r.county) & (w["year"] == r.year) & (w["month"].isin(months))]
        rows.append({
            "season_temp_c": part["temp_mean_c"].mean(),
            "season_rain_mm": part["rain_mm"].sum() if len(part) else np.nan,
            "season_max_day_rain_mm": part["rain_mm"].max(),
            "season_radiation": part["radiation_mj_m2"].mean(),
            "season_max_wind_kmh": part["wind_max_kmh"].max(),
        })
    feats = pd.concat([yields.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    return feats.merge(soil, on="county", how="left")


def train_yield(cfg: Config, path: Path) -> dict:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error

    from smart_agri.data.soil import load_soil
    from smart_agri.data.weather import load_weather

    data = yield_features(load_yields(path, cfg), load_weather(cfg), load_soil(cfg), cfg)
    data = pd.get_dummies(data, columns=["crop"], dtype=float)
    feature_cols = [c for c in data.columns if c not in {"year", "county", "harvested_area_ha", "production_t", "yield_t_ha"}]
    last_year = data["year"].max()
    train, test = data[data["year"] < last_year], data[data["year"] == last_year]
    if train.empty or test.empty:
        raise ValueError("need at least two different years of yield data")
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42)
    model.fit(train[feature_cols].fillna(-1), train["yield_t_ha"])
    pred = model.predict(test[feature_cols].fillna(-1))
    mae = mean_absolute_error(test["yield_t_ha"], pred)
    # Baseline: each crop's average yield in earlier years.
    crop_cols = [c for c in feature_cols if c.startswith("crop_")]
    base = test[crop_cols].idxmax(axis=1).map(
        train.assign(k=train[crop_cols].idxmax(axis=1)).groupby("k")["yield_t_ha"].mean()
    )
    out = {"test_year": int(last_year), "mae_t_ha": mae, "mae_baseline_t_ha": float(np.mean(np.abs(base - test["yield_t_ha"]))),
           "n_train": len(train), "n_test": len(test)}
    log.info("yield model: %s", out)
    return out
