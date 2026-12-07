"""Synthetic raw data in the exact formats the real downloads produce.

Used by the tests (no network) and by CI to build a throwaway model for the
Docker smoke test:  python -m tests.make_demo_artifacts <repo_root>

The fake prices have seasonality, persistence and a weather effect (heavy rain
in producing counties pushes prices up a week or two later), so the model has
something real to learn and the promotion gate can pass.
"""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from smart_agri.config import Config, load_config


def write_raw(cfg: Config, start: str = "2016-01-01", seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(cfg.end_date)
    days = pd.date_range(pd.Timestamp(start) - timedelta(days=60), end, freq="D")
    doy = days.dayofyear.to_numpy()
    season = np.sin(2 * np.pi * (doy - 110) / 365.25)  # peaks in July

    (cfg.raw_dir / "weather").mkdir(parents=True, exist_ok=True)
    weather = {}
    for county in cfg.counties.values():
        wet = rng.random(len(days)) < (0.25 + 0.2 * season)
        rain = np.where(wet, rng.gamma(1.2, 12 + 10 * np.clip(season, 0, None)), 0.0)
        storms = rng.random(len(days)) < 0.004 * np.clip(season + 0.3, 0, None)
        rain = rain + storms * rng.uniform(150, 400, len(days))
        df = pd.DataFrame({
            "county": county.id, "date": days,
            "temp_mean_c": 23 + 5.5 * season + rng.normal(0, 1.2, len(days)),
            "rain_mm": rain.round(1),
            "humidity_pct": np.clip(78 + 6 * season + rng.normal(0, 4, len(days)), 40, 100),
            "radiation_mj_m2": np.clip(15 + 6 * season + rng.normal(0, 3, len(days)), 1, 30),
            "wind_max_kmh": 15 + rng.gamma(2, 3, len(days)) + storms * 60,
        })
        df["temp_max_c"], df["temp_min_c"] = df["temp_mean_c"] + 4, df["temp_mean_c"] - 4
        df.to_parquet(cfg.raw_dir / "weather" / f"{county.id}.parquet", index=False)
        weather[county.id] = df.set_index("date")["rain_mm"]

    soil = pd.DataFrame([{"county": c, "ph": round(rng.uniform(4.8, 7.2), 2), "nitrogen_g_kg": 1.5,
                          "soc_g_kg": 15.0, "clay_pct": 25.0, "sand_pct": 35.0, "cec_cmol_kg": 12.0}
                         for c in cfg.counties])
    soil.to_parquet(cfg.raw_dir / "soil.parquet", index=False)

    (cfg.raw_dir / "prices").mkdir(parents=True, exist_ok=True)
    trade_days = days[(days >= pd.Timestamp(start)) & (days.dayofweek < 6)]
    markets = [("109", "台北一"), ("400", "台中市"), ("800", "高雄市")]
    for k, crop in enumerate(cfg.crops.values()):
        rain = sum(weather[c] for c in crop.producing_counties) / len(crop.producing_counties)
        shock = rain.rolling(14).sum().shift(5).reindex(trade_days).fillna(0).to_numpy()
        d = trade_days.dayofyear.to_numpy()
        base = np.log(20 + 8 * k) + 0.35 * np.sin(2 * np.pi * (d - 30 * k) / 365.25)
        ar = np.zeros(len(trade_days))
        for i in range(1, len(ar)):
            ar[i] = 0.97 * ar[i - 1] + rng.normal(0, 0.05)
        logp = base + ar + 0.002 * np.clip(shock - 120, 0, None)
        rows = []
        for code, name in markets:
            p = np.exp(logp + rng.normal(0, 0.06, len(logp)))
            rows.append(pd.DataFrame({
                "trade_date": trade_days, "category_code": "N04", "crop_code": f"X{k}", "crop_name": crop.moa_name,
                "market_code": code, "market_name": name, "price_high": p * 1.3, "price_mid": p,
                "price_low": p * 0.7, "price_avg": p.round(1),
                "volume_kg": rng.uniform(2000, 9000, len(p)).round(0),
            }))
        pd.concat(rows).to_parquet(cfg.raw_dir / "prices" / f"{crop.id}.parquet", index=False)


def build(cfg: Config, track: bool = False) -> dict:
    from smart_agri.prepare import prepare
    from smart_agri.registry import promote
    from smart_agri.train import train

    write_raw(cfg)
    prepare(cfg)
    meta = train(cfg, track=track)
    promote(cfg, force=True)
    return meta


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    build(load_config(root / "config.yaml"))
    print("demo artifacts written to", root / "models" / "production")
