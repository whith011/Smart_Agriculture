"""Stage 3: train, evaluate against baselines, and track everything in MLflow.

Key choices (explained in docs/WALKTHROUGH.md):
* Time-based split, never random: train on the past, validate on the next
  year, test on the most recent period - exactly how the model is used.
* The model predicts the log price CHANGE, not the price, so one model can
  serve NT$15/kg cabbage and NT$60/kg guava.
* Baselines: "naive" (next week = this week) and "seasonal" (same week last
  year). A forecast that cannot beat naive is not worth deploying.
* Quantile models give an 80% interval; we check its real coverage.
"""

from __future__ import annotations

import json
import logging
import platform
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd

from smart_agri import __version__
from smart_agri.config import Config
from smart_agri.features import CATEGORICAL, FEATURES
from smart_agri.model_bundle import PriceModel, save_bundle
from smart_agri.prepare import load_features

log = logging.getLogger(__name__)


def split(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train/validation/test by time. A row belongs to a period only if its
    TARGET week does too, so no label from a later period leaks backwards."""
    val_start, test_start = pd.Timestamp(cfg.model["val_start"]), pd.Timestamp(cfg.model["test_start"])
    df = df[df["target"].notna()]
    train = df[df["target_week"] < val_start]
    val = df[(df["week"] >= val_start) & (df["target_week"] < test_start)]
    test = df[df["week"] >= test_start]
    return train, val, test


def evaluate(pred: pd.DataFrame, df: pd.DataFrame) -> dict[str, float]:
    actual = df["target_price"].to_numpy()
    out = {}
    for name, forecast in {
        "model": pred["forecast_price"].to_numpy(),
        "naive": df["price"].to_numpy(),
        "seasonal": df["baseline_seasonal"].to_numpy(),
    }.items():
        ok = ~np.isnan(forecast)
        err = forecast[ok] - actual[ok]
        out[f"mae_{name}"] = float(np.mean(np.abs(err)))
        out[f"mape_{name}"] = float(np.mean(np.abs(err) / actual[ok]))
    out["skill_vs_naive"] = 1 - out["mae_model"] / out["mae_naive"]
    inside = (actual >= pred["low_price"].to_numpy()) & (actual <= pred["high_price"].to_numpy())
    out["interval_coverage"] = float(inside.mean())
    out["n"] = int(len(df))
    return out


def per_crop(pred: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for crop, idx in df.groupby("crop", observed=True).groups.items():
        rows.append({"crop": crop, **evaluate(pred.loc[idx], df.loc[idx])})
    return pd.DataFrame(rows)


def _fit(params: dict, X: pd.DataFrame, y: pd.Series, Xv: pd.DataFrame, yv: pd.Series, rounds: int, stop: int):
    dtrain = lgb.Dataset(X, y, categorical_feature=CATEGORICAL, free_raw_data=False)
    dval = lgb.Dataset(Xv, yv, reference=dtrain)
    booster = lgb.train(params, dtrain, rounds, valid_sets=[dval], callbacks=[lgb.early_stopping(stop, verbose=False)])
    return booster, booster.best_iteration or rounds


def calibrate_interval(stage1: dict, quantiles: list[float], Xv: pd.DataFrame, yv: np.ndarray) -> tuple[float, float]:
    """Quantile models are often over-confident. Widen (or narrow) the interval
    by the smallest factor k that gives the nominal coverage on validation data
    the models did not train on - a simple split-conformal style calibration."""
    point = stage1["point"].predict(Xv)
    lo = np.minimum(stage1[quantiles[0]].predict(Xv), point)
    hi = np.maximum(stage1[quantiles[-1]].predict(Xv), point)
    nominal = quantiles[-1] - quantiles[0]

    def coverage(k: float) -> float:
        return float(np.mean((yv >= point - k * (point - lo)) & (yv <= point + k * (hi - point))))

    for k in np.arange(0.5, 4.001, 0.05):
        if coverage(k) >= nominal:
            return round(float(k), 2), coverage(1.0)
    return 4.0, coverage(1.0)


def train(cfg: Config, track: bool = True) -> dict:
    df = load_features(cfg)
    train_df, val_df, test_df = split(df, cfg)
    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise RuntimeError(f"empty split: train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    log.info("split: train=%d val=%d test=%d rows", len(train_df), len(val_df), len(test_df))

    lgb_cfg = dict(cfg.model["lightgbm"])
    rounds, stop = lgb_cfg.pop("num_boost_round"), lgb_cfg.pop("early_stopping_rounds")
    base = {**lgb_cfg, "verbosity": -1}
    quantiles = [float(q) for q in cfg.model["quantiles"]]

    def X(d):
        return d[FEATURES]

    # 1) choose the number of trees on validation; 2) refit on train+val with that number.
    full = pd.concat([train_df, val_df])
    specs = {"point": base, **{q: {**base, "objective": "quantile", "alpha": q} for q in quantiles}}
    boosters, best_iters, stage1 = {}, {}, {}
    for key, params in specs.items():
        stage1[key], best = _fit(params, X(train_df), train_df["target"], X(val_df), val_df["target"], rounds, stop)
        best_iters[str(key)] = best
        boosters[key] = lgb.train(params, lgb.Dataset(X(full), full["target"], categorical_feature=CATEGORICAL), best)
    interval_scale, raw_cov = calibrate_interval(stage1, quantiles, X(val_df), val_df["target"].to_numpy())
    log.info("interval: raw validation coverage %.0f%%, width scaled x%.2f to reach %.0f%%",
             100 * raw_cov, interval_scale, 100 * (quantiles[-1] - quantiles[0]))

    trained_at = datetime.now(timezone.utc)
    run_id = trained_at.strftime("%Y%m%dT%H%M%SZ")
    manifest_path = cfg.processed_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    meta = {
        "run_id": run_id,
        "mlflow_run_id": None,
        "trained_at": trained_at.isoformat(),
        "package_version": __version__,
        "horizon_weeks": int(cfg.model["horizon_weeks"]),
        "features": FEATURES,
        "crop_categories": list(cfg.crops),
        "quantiles": quantiles,
        "interval_scale": interval_scale,
        "interval_raw_val_coverage": raw_cov,
        "periods": {
            "train": [str(train_df["week"].min().date()), str(train_df["week"].max().date())],
            "val": [str(val_df["week"].min().date()), str(val_df["week"].max().date())],
            "test": [str(test_df["week"].min().date()), str(test_df["week"].max().date())],
        },
        "data_version": manifest.get("data_version"),
        "lightgbm_params": base,
        "best_iterations": best_iters,
        "python": platform.python_version(),
        "lightgbm": lgb.__version__,
    }
    bundle_dir = cfg.models_dir / "candidates" / run_id
    save_bundle(bundle_dir, boosters["point"], {q: boosters[q] for q in quantiles}, meta)

    # Evaluate the saved bundle exactly as the API will load it.
    model = PriceModel(bundle_dir)
    pred = model.predict(test_df)
    metrics = evaluate(pred, test_df)
    crops = per_crop(pred, test_df)
    importance = pd.DataFrame(
        {"feature": FEATURES, "gain": boosters["point"].feature_importance("gain")}
    ).sort_values("gain", ascending=False)
    meta["metrics"] = metrics
    meta["per_crop"] = crops.to_dict("records")
    log.info("test: MAE model %.2f vs naive %.2f NT$/kg (skill %.1f%%), interval coverage %.0f%%",
             metrics["mae_model"], metrics["mae_naive"], 100 * metrics["skill_vs_naive"],
             100 * metrics["interval_coverage"])

    if track:
        meta["mlflow_run_id"] = _log_mlflow(cfg, meta, metrics, crops, importance, bundle_dir, boosters["point"])
    save_bundle(bundle_dir, boosters["point"], {q: boosters[q] for q in quantiles}, meta)
    crops.to_csv(bundle_dir / "per_crop_metrics.csv", index=False)
    importance.to_csv(bundle_dir / "feature_importance.csv", index=False)
    return meta


def _log_mlflow(cfg, meta, metrics, crops, importance, bundle_dir, point) -> str:
    import mlflow  # imported here so serving never needs MLflow

    mlflow.set_tracking_uri(cfg.mlflow_uri())
    name = cfg.mlflow["experiment"]
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        # Artifacts go to an explicit place (not ./mlruns of whatever folder you ran from).
        mlflow.create_experiment(name, artifact_location=cfg.mlflow_artifact_location())
    mlflow.set_experiment(name)
    with mlflow.start_run(run_name=meta["run_id"]) as run:
        mlflow.set_tags({"data_version": meta["data_version"], "bundle_id": meta["run_id"],
                         "horizon_weeks": meta["horizon_weeks"]})
        mlflow.log_params({**{f"lgb_{k}": v for k, v in meta["lightgbm_params"].items()},
                           **{f"best_iter_{k}": v for k, v in meta["best_iterations"].items()},
                           "horizon_weeks": meta["horizon_weeks"], "val_start": cfg.model["val_start"],
                           "test_start": cfg.model["test_start"], "n_features": len(meta["features"]),
                           "interval_scale": meta["interval_scale"]})
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        for row in crops.to_dict("records"):
            mlflow.log_metric(f"mae_model_{row['crop']}", row["mae_model"])
            mlflow.log_metric(f"skill_{row['crop']}", row["skill_vs_naive"])
        mlflow.log_text(crops.to_csv(index=False), "per_crop_metrics.csv")
        mlflow.log_text(importance.to_csv(index=False), "feature_importance.csv")
        for name in ("manifest.json", "validation_report.json"):
            p = cfg.processed_dir / name
            if p.exists():
                mlflow.log_artifact(str(p), "data")
        mlflow.log_artifacts(str(bundle_dir), "bundle")
        mlflow.lightgbm.log_model(point, name="model", registered_model_name=cfg.mlflow["registered_model"])
        return run.info.run_id
