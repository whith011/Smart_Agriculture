"""Data quality gates.

Bad data silently produces bad models, so the pipeline checks the data before
training. "error" stops the pipeline; "warning" is recorded in the report and
logged to MLflow so someone can look at it.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from smart_agri.config import Config

log = logging.getLogger(__name__)


@dataclass
class Issue:
    level: str   # "error" | "warning"
    source: str
    message: str


class DataValidationError(RuntimeError):
    pass


def check_prices(prices: pd.DataFrame, cfg: Config) -> list[Issue]:
    issues: list[Issue] = []
    required = {"trade_date", "crop", "market_name", "price_avg", "volume_kg"}
    if missing := required - set(prices.columns):
        return [Issue("error", "prices", f"missing columns {sorted(missing)}")]
    for crop in cfg.crops:
        part = prices[prices["crop"] == crop]
        if part.empty:
            issues.append(Issue("error", "prices", f"{crop}: no rows"))
            continue
        age = (pd.Timestamp(cfg.end_date) - part["trade_date"].max()).days
        if age > 21:
            issues.append(Issue("warning", "prices", f"{crop}: newest trade is {age} days old (out of season?)"))
        median = part["price_avg"].median()
        extreme = (part["price_avg"] > 20 * median).mean()
        if extreme > 0.001:
            issues.append(Issue("warning", "prices", f"{crop}: {extreme:.2%} of rows above 20x median price"))
    if (prices["price_avg"] <= 0).any() or (prices["volume_kg"] <= 0).any():
        issues.append(Issue("error", "prices", "non-positive price or volume"))
    if "price_high" in prices and (prices["price_high"] < prices["price_low"]).mean() > 0.01:
        issues.append(Issue("warning", "prices", "more than 1% of rows have high price < low price"))
    return issues


def check_weather(weather: pd.DataFrame, cfg: Config) -> list[Issue]:
    issues: list[Issue] = []
    for county in cfg.counties:
        part = weather[weather["county"] == county]
        if part.empty:
            issues.append(Issue("error", "weather", f"{county}: no rows"))
            continue
        expected = (part["date"].max() - part["date"].min()).days + 1
        if len(part) < expected:
            issues.append(Issue("warning", "weather", f"{county}: {expected - len(part)} missing days"))
        nulls = part[["rain_mm", "temp_mean_c"]].isna().mean().max()
        if nulls > 0.01:
            issues.append(Issue("warning", "weather", f"{county}: {nulls:.1%} null rain/temperature"))
    if (weather["rain_mm"] < 0).any():
        issues.append(Issue("error", "weather", "negative rainfall"))
    if not weather["temp_mean_c"].dropna().between(-15, 45).all():
        issues.append(Issue("error", "weather", "temperature outside -15..45 C"))
    return issues


def check_soil(soil: pd.DataFrame, cfg: Config) -> list[Issue]:
    issues: list[Issue] = []
    for county in cfg.counties:
        row = soil[soil["county"] == county]
        if row.empty:
            issues.append(Issue("error", "soil", f"{county}: missing"))
        elif row["ph"].isna().any():
            issues.append(Issue("warning", "soil", f"{county}: SoilGrids has no pH here (urban/water pixel?)"))
    ph = soil["ph"].dropna()
    if not ph.between(3, 10).all():
        issues.append(Issue("error", "soil", "pH outside 3..10"))
    return issues


def check_features(features: pd.DataFrame, feature_cols: list[str]) -> list[Issue]:
    issues: list[Issue] = []
    numeric = features[[c for c in feature_cols if c != "crop"]]
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        issues.append(Issue("error", "features", "infinite values in features"))
    weeks = features.groupby("crop", observed=True)["week"].count()
    for crop, n in weeks.items():
        if n < 104:
            issues.append(Issue("warning", "features", f"{crop}: only {n} priced weeks (< 2 years)"))
    target = features["target"].dropna()
    if (target.abs() > 3).any():  # a 20x jump in one week
        issues.append(Issue("warning", "features", f"{int((target.abs() > 3).sum())} weekly moves above 20x"))
    return issues


def report(issues: list[Issue], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(i) for i in issues], ensure_ascii=False, indent=2), encoding="utf-8")
    for i in issues:
        (log.error if i.level == "error" else log.warning)("[%s] %s", i.source, i.message)
    errors = [i for i in issues if i.level == "error"]
    if errors:
        raise DataValidationError(f"{len(errors)} data errors - see {path}")
