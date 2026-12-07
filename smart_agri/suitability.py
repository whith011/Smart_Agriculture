"""Rule-based crop suitability for a county from soil and long-term climate.

This is the "can it grow here?" half of a recommendation (the price model is
the "is it worth it?" half). It is deliberately rules, not ML: Taiwan has no
open per-farm outcome data to learn suitability from, and agronomic ranges are
easy to explain and correct. Each factor gets a 0-1 score from a trapezoid:

    score 1 inside [opt_min, opt_max], falling linearly to 0 at abs_min / abs_max

The crop's overall score is the LOWEST factor (Liebig's law of the minimum:
the scarcest resource limits growth), and we report which factor that was.
"""

from __future__ import annotations

import math

import pandas as pd

from smart_agri.config import Config, Crop

FACTORS = ("temperature", "rainfall", "ph")


def trapezoid(x: float | None, r: list[float]) -> float | None:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    a, b, c, d = r
    if x <= a or x >= d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)


def county_profiles(weather: pd.DataFrame, soil: pd.DataFrame) -> pd.DataFrame:
    """Per county: topsoil properties + monthly climate normals (complete years only)."""
    df = weather.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    days = df.groupby(["county", "year"])["date"].count()
    full_years = days[days >= 365].reset_index()[["county", "year"]]
    df = df.merge(full_years, on=["county", "year"])
    monthly = df.groupby(["county", "year", "month"]).agg(temp=("temp_mean_c", "mean"), rain=("rain_mm", "sum"))
    normals = monthly.groupby(["county", "month"]).mean().unstack("month")
    normals.columns = [f"{v}_m{m:02d}" for v, m in normals.columns]
    years = full_years.groupby("county")["year"].agg(["min", "max"]).rename(columns={"min": "climate_from", "max": "climate_to"})
    return soil.set_index("county").join(normals, how="outer").join(years).reset_index()


def season_climate(profile: pd.Series, crop: Crop) -> tuple[float, float]:
    temps = [profile[f"temp_m{m:02d}"] for m in crop.season_months]
    rains = [profile[f"rain_m{m:02d}"] for m in crop.season_months]
    return float(sum(temps) / len(temps)), float(sum(rains))


def score_crop(profile: pd.Series, crop: Crop, ph_override: float | None = None) -> dict:
    temp, rain = season_climate(profile, crop)
    ph = ph_override if ph_override is not None else profile.get("ph")
    ph = None if ph is None or pd.isna(ph) else float(ph)
    scores = {
        "temperature": trapezoid(temp, crop.temp_c),
        "rainfall": trapezoid(rain, crop.season_rain_mm),
        "ph": trapezoid(ph, crop.ph),
    }
    known = {k: v for k, v in scores.items() if v is not None}
    limiting = min(known, key=known.get) if known else None
    if limiting and known[limiting] >= 1.0:
        limiting = None  # every factor is optimal: nothing is limiting
    return {
        "score": round(min(known.values()), 3) if known else None,
        "limiting_factor": limiting,
        "factor_scores": {k: (None if v is None else round(v, 3)) for k, v in scores.items()},
        "inputs": {
            "season_mean_temp_c": round(temp, 1),
            "season_rain_mm": round(rain),
            "ph": None if ph is None else round(ph, 2),
            "ph_source": "measured" if ph_override is not None else "SoilGrids estimate",
        },
    }


def score_all(profile: pd.Series, cfg: Config, ph_override: float | None = None) -> dict[str, dict]:
    return {cid: score_crop(profile, crop, ph_override) for cid, crop in cfg.crops.items()}
