"""Stage 6: is the production model still fit for purpose?

Two questions, answered on fresh data every week:
* Data drift - do recent inputs look like the training data? Measured with the
  Population Stability Index (PSI) per feature: < 0.1 stable, 0.1-0.2 watch,
  > 0.2 shifted (e.g. a new pest, a typhoon season, a market rule change).
* Performance - on the recent weeks whose outcome we now know, does the model
  still beat the naive forecast?
Either alert is a reason to retrain (the retrain workflow does it weekly anyway)
and to look at the data.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from smart_agri.config import Config
from smart_agri.model_bundle import PriceModel
from smart_agri.prepare import load_features
from smart_agri.train import evaluate

log = logging.getLogger(__name__)


def psi(reference: pd.Series, current: pd.Series, bins: int | None = None) -> float:
    """Population Stability Index over quantile bins of the reference.
    Small samples get fewer bins (~25 rows per bin) and add-0.5 smoothing, because an
    empty bin in a 96-row sample would otherwise look like a huge shift."""
    ref, cur = reference.dropna().to_numpy(), current.dropna().to_numpy()
    if len(cur) < 20 or len(ref) < 40:
        return float("nan")
    bins = bins or int(np.clip(len(cur) // 25, 3, 10))
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    k = len(edges) - 1
    r = (np.histogram(ref, edges)[0] + 0.5) / (len(ref) + 0.5 * k)
    c = (np.histogram(cur, edges)[0] + 0.5) / (len(cur) + 0.5 * k)
    return float(np.sum((c - r) * np.log(c / r)))


def monitor(cfg: Config) -> dict:
    model = PriceModel(cfg.production_dir)
    df = load_features(cfg)
    train_end = pd.Timestamp(model.meta["periods"]["train"][1])
    recent_start = df["week"].max() - pd.Timedelta(weeks=int(cfg.monitoring["recent_weeks"]))
    reference, current = df[df["week"] <= train_end], df[df["week"] > recent_start]
    # Compare like with like: autumn weeks against autumn weeks of the training years,
    # otherwise every seasonal feature (temperature, rain, week of year) "drifts".
    woy = lambda s: s.dt.isocalendar().week.astype(int)  # noqa: E731
    season = {(w + d - 1) % 52 + 1 for w in woy(current["week"]) for d in range(-2, 3)}
    reference = reference[woy(reference["week"]).isin(season)]

    calendar = {"crop", "week_sin", "week_cos"}  # deterministic, not data
    drift = {f: psi(reference[f], current[f]) for f in model.features if f not in calendar}
    drifted = {f: round(v, 3) for f, v in drift.items() if v > cfg.monitoring["psi_alert"]}

    known = current[current["target"].notna()]
    perf = evaluate(model.predict(known), known) if len(known) else {}
    alerts = []
    if drifted:
        alerts.append(f"drift in {len(drifted)} features: {drifted}")
    if perf and perf["skill_vs_naive"] < 0:
        alerts.append(f"model worse than naive on the last {cfg.monitoring['recent_weeks']} weeks "
                      f"(skill {perf['skill_vs_naive']:.3f})")
    data_age_days = (pd.Timestamp(cfg.end_date) - df["week"].max()).days
    if data_age_days > 14:
        alerts.append(f"newest data week is {data_age_days} days old - is ingestion running?")

    result = {
        "model": model.run_id,
        "window": [str(current["week"].min().date()), str(current["week"].max().date())],
        "psi": {k: (None if np.isnan(v) else round(v, 4)) for k, v in drift.items()},
        "recent_performance": perf,
        "alerts": alerts,
    }
    path = cfg.processed_dir / "monitoring_report.json"
    path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    for a in alerts:
        log.warning("ALERT: %s", a)
    if not alerts:
        log.info("monitoring: no alerts (report: %s)", path)
    return result
