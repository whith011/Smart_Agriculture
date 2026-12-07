"""The model "bundle": everything needed to make a forecast, in one folder.

    point.txt      LightGBM model for the median price change
    q10.txt/q90.txt  LightGBM quantile models -> an 80% prediction interval
    metadata.json  features, crop list, horizon, metrics, data version, run id

The API loads a bundle with only lightgbm + pandas - no MLflow, no training
code - which keeps the serving container small and its behaviour predictable.
MLflow keeps a copy of every bundle (artifact "bundle") for lineage.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


class PriceModel:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "metadata.json").read_text(encoding="utf-8"))
        self.point = lgb.Booster(model_file=str(self.path / "point.txt"))
        self.quantiles = {
            q: lgb.Booster(model_file=str(self.path / f"q{int(round(q * 100)):02d}.txt"))
            for q in self.meta["quantiles"]
        }

    @property
    def features(self) -> list[str]:
        return self.meta["features"]

    @property
    def run_id(self) -> str:
        return self.meta["run_id"]

    def matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features].copy()
        X["crop"] = pd.Categorical(df["crop"].astype(str), categories=self.meta["crop_categories"])
        return X

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return forecast price and interval for each row (needs `price` + features)."""
        X = self.matrix(df)
        out = pd.DataFrame(index=df.index)
        out["pred_log_return"] = self.point.predict(X)
        qs = sorted(self.quantiles)
        point = out["pred_log_return"].to_numpy()
        # Quantile models are trained separately and can cross the point forecast; clamp them.
        lo = np.minimum(self.quantiles[qs[0]].predict(X), point)
        hi = np.maximum(self.quantiles[qs[-1]].predict(X), point)
        k = float(self.meta.get("interval_scale", 1.0))  # calibrated on validation data in train.py
        price = df["price"].to_numpy(dtype=float)
        out["forecast_price"] = price * np.exp(point)
        out["low_price"] = price * np.exp(point - k * (point - lo))
        out["high_price"] = price * np.exp(point + k * (hi - point))
        return out


def save_bundle(path: Path, point: lgb.Booster, quantiles: dict[float, lgb.Booster], meta: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    point.save_model(str(path / "point.txt"))
    for q, booster in quantiles.items():
        booster.save_model(str(path / f"q{int(round(q * 100)):02d}.txt"))
    (path / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
