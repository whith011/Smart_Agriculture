"""Turn raw daily data into one row per (crop, week) the model can learn from.

Why weekly? Daily wholesale prices are noisy (market holidays, single bad
lots), and farmers plan harvest and shipping by the week. Each row describes
everything known at the END of week t; the target is the price change from
week t to week t + horizon. Every feature only looks backwards (shift >= 0),
which tests/test_features.py checks, so the model never sees the future.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from smart_agri.config import Config

PRICE_FEATURES = [
    "log_price",       # level: log of this week's volume-weighted price
    "ret_1w",          # momentum: change vs last week
    "ret_4w",          # change vs 4 weeks ago
    "dev_ma4",         # how far above/below the 4-week average
    "dev_ma12",        # ... the 12-week average (mean reversion)
    "dev_last_year",   # vs the same week last year (seasonality)
    "log_volume",      # supply arriving at market
    "vol_dev_ma4",     # supply surge / shortage vs recent weeks
    "vol_dev_last_year",
    "n_markets",       # how many markets traded it (breadth of supply)
]
CALENDAR_FEATURES = ["week_sin", "week_cos"]
WEATHER_FEATURES = [
    "rain_1w",         # mm in producing counties this week
    "rain_4w",         # mm over the last 4 weeks (waterlogging, disease)
    "rain_max_day_2w", # heaviest single day in 2 weeks - typhoon / plum-rain proxy
    "temp_4w",         # mean temperature over 4 weeks (growth speed)
    "humidity_4w",
    "radiation_4w",    # sunshine energy (growth)
    "wind_max_2w",     # strongest wind in 2 weeks - typhoon damage proxy
]
FEATURES = ["crop", *PRICE_FEATURES, *CALENDAR_FEATURES, *WEATHER_FEATURES]
CATEGORICAL = ["crop"]


def weekly_prices(prices: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Daily market rows -> one volume-weighted price per crop per week (Mon-Sun)."""
    df = prices.copy()
    df["week"] = df["trade_date"].dt.to_period("W-SUN").dt.start_time
    df["value"] = df["price_avg"] * df["volume_kg"]
    g = (
        df.groupby(["crop", "week"])
        .agg(value=("value", "sum"), volume_kg=("volume_kg", "sum"),
             n_markets=("market_name", "nunique"), n_days=("trade_date", "nunique"))
        .reset_index()
    )
    g["price"] = g["value"] / g["volume_kg"]
    g = g.drop(columns="value")
    if as_of is not None:
        # Drop the current, incomplete week: a Tuesday-only "week" is not comparable.
        g = g[g["week"] + pd.Timedelta(days=6) < as_of.normalize()]
    # Full weekly calendar per crop so shifts are in weeks, not rows.
    out = []
    for crop, part in g.groupby("crop"):
        idx = pd.date_range(part["week"].min(), part["week"].max(), freq="W-MON")
        part = part.set_index("week").reindex(idx).rename_axis("week").reset_index()
        part["crop"] = crop
        out.append(part)
    return pd.concat(out, ignore_index=True)[["crop", "week", "price", "volume_kg", "n_markets", "n_days"]]


def weekly_weather(weather: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Daily county weather -> weekly weather per crop (mean of its producing counties)."""
    df = weather.copy()
    df["week"] = df["date"].dt.to_period("W-SUN").dt.start_time
    county_week = (
        df.groupby(["county", "week"])
        .agg(rain_mm=("rain_mm", "sum"), rain_max_day=("rain_mm", "max"), temp_c=("temp_mean_c", "mean"),
             humidity=("humidity_pct", "mean"), radiation=("radiation_mj_m2", "mean"), wind_max=("wind_max_kmh", "max"),
             days=("rain_mm", "count"))
        .reset_index()
    )
    # A week with missing days would understate its rain total: leave it empty instead.
    county_week = county_week[county_week["days"] == 7].drop(columns="days")
    out = []
    for crop in cfg.crops.values():
        part = county_week[county_week["county"].isin(crop.producing_counties)]
        part = part.groupby("week").mean(numeric_only=True).reset_index()
        part["crop"] = crop.id
        out.append(part)
    return pd.concat(out, ignore_index=True)


def build_features(wp: pd.DataFrame, ww: pd.DataFrame, cfg: Config, horizon: int | None = None) -> pd.DataFrame:
    horizon = horizon or int(cfg.model["horizon_weeks"])
    rows = []
    for crop in cfg.crops:
        p = wp[wp["crop"] == crop].sort_values("week").set_index("week")
        if p.empty:
            continue
        w = ww[ww["crop"] == crop].set_index("week").sort_index()
        w = w.reindex(pd.date_range(min(w.index.min(), p.index.min()), p.index.max(), freq="W-MON"))
        f = pd.DataFrame(index=p.index)
        price, vol = p["price"], p["volume_kg"]
        logp, logv = np.log(price), np.log(vol)
        f["crop"] = crop
        f["price"] = price
        f["volume_kg"] = vol
        f["log_price"] = logp
        f["ret_1w"] = logp - logp.shift(1)
        f["ret_4w"] = logp - logp.shift(4)
        f["dev_ma4"] = logp - np.log(price.rolling(4, min_periods=2).mean())
        f["dev_ma12"] = logp - np.log(price.rolling(12, min_periods=6).mean())
        f["dev_last_year"] = logp - logp.shift(52)
        f["log_volume"] = logv
        f["vol_dev_ma4"] = logv - np.log(vol.rolling(4, min_periods=2).mean())
        f["vol_dev_last_year"] = logv - logv.shift(52)
        f["n_markets"] = p["n_markets"]
        woy = f.index.isocalendar().week.astype(float).to_numpy()
        f["week_sin"] = np.sin(2 * np.pi * woy / 52.18)
        f["week_cos"] = np.cos(2 * np.pi * woy / 52.18)
        wf = pd.DataFrame(index=w.index)
        wf["rain_1w"] = w["rain_mm"]
        wf["rain_4w"] = w["rain_mm"].rolling(4, min_periods=3).sum()
        wf["rain_max_day_2w"] = w["rain_max_day"].rolling(2, min_periods=1).max()
        wf["temp_4w"] = w["temp_c"].rolling(4, min_periods=3).mean()
        wf["humidity_4w"] = w["humidity"].rolling(4, min_periods=3).mean()
        wf["radiation_4w"] = w["radiation"].rolling(4, min_periods=3).mean()
        wf["wind_max_2w"] = w["wind_max"].rolling(2, min_periods=1).max()
        f = f.join(wf, how="left")
        # Target and baselines (never used as features).
        f["target_week"] = f.index + pd.Timedelta(weeks=horizon)
        f["target_price"] = price.shift(-horizon)
        f["target"] = logp.shift(-horizon) - logp
        f["baseline_seasonal"] = price.shift(52 - horizon) if horizon < 52 else np.nan
        rows.append(f[f["price"].notna()].reset_index(names="week"))
    out = pd.concat(rows, ignore_index=True)
    out["crop"] = pd.Categorical(out["crop"], categories=list(cfg.crops))
    return out


def latest_rows(features: pd.DataFrame) -> pd.DataFrame:
    """The newest complete week per crop: what the API forecasts from."""
    idx = features.groupby("crop", observed=True)["week"].idxmax()
    return features.loc[idx].reset_index(drop=True)
