"""Stage 4: decide whether a newly trained model replaces the production one.

Promotion is a rule, not a feeling. A candidate is promoted only if, on the
same up-to-date test weeks:
  1. it beats the naive forecast by at least `min_skill`, and
  2. its MAE is no more than `tolerance` worse than the current production
     model (re-scored on today's data, so the comparison is fair).
Every decision is appended to models/promotion_log.jsonl and, when MLflow is
used, the promoted version gets the registry alias "production".
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

from smart_agri.config import Config
from smart_agri.model_bundle import PriceModel
from smart_agri.prepare import load_features
from smart_agri.train import evaluate, split

log = logging.getLogger(__name__)


def latest_candidate(cfg: Config) -> Path:
    candidates = sorted((cfg.models_dir / "candidates").glob("*/metadata.json"))
    if not candidates:
        raise FileNotFoundError("no candidate models - run `python -m smart_agri train` first")
    return candidates[-1].parent


def promote(cfg: Config, bundle_id: str | None = None, force: bool = False) -> dict:
    cand_dir = cfg.models_dir / "candidates" / bundle_id if bundle_id else latest_candidate(cfg)
    candidate = PriceModel(cand_dir)
    _, _, test = split(load_features(cfg), cfg)
    cand_metrics = evaluate(candidate.predict(test), test)
    decision = {"candidate": candidate.run_id, "candidate_metrics": cand_metrics, "forced": force}

    prod_metrics = None
    if (cfg.production_dir / "metadata.json").exists():
        production = PriceModel(cfg.production_dir)
        prod_metrics = evaluate(production.predict(test), test)
        decision["production"] = production.run_id
        decision["production_metrics"] = prod_metrics

    p = cfg.promotion
    reasons = []
    if cand_metrics["skill_vs_naive"] < p["min_skill"]:
        reasons.append(f"skill vs naive {cand_metrics['skill_vs_naive']:.3f} < required {p['min_skill']}")
    if prod_metrics and cand_metrics["mae_model"] > prod_metrics["mae_model"] * (1 + p["tolerance"]):
        reasons.append(f"MAE {cand_metrics['mae_model']:.3f} worse than production {prod_metrics['mae_model']:.3f}")
    promoted = force or not reasons
    decision.update(promoted=promoted, reasons=reasons, decided_at=datetime.now(timezone.utc).isoformat())

    if promoted:
        tmp = cfg.models_dir / "production.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(cand_dir, tmp)
        shutil.rmtree(cfg.production_dir, ignore_errors=True)
        tmp.rename(cfg.production_dir)  # swap in one step so the API never reads half a model
        _alias_in_mlflow(cfg, candidate.meta.get("mlflow_run_id"))
        log.info("PROMOTED %s to production", candidate.run_id)
    else:
        log.warning("NOT promoted %s: %s", candidate.run_id, "; ".join(reasons))

    with open(cfg.models_dir / "promotion_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(decision, default=str) + "\n")
    return decision


def _alias_in_mlflow(cfg: Config, mlflow_run_id: str | None) -> None:
    if not mlflow_run_id:
        return
    try:
        import mlflow
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(cfg.mlflow_uri())
        client = MlflowClient()
        name = cfg.mlflow["registered_model"]
        for v in client.search_model_versions(f"name='{name}'"):
            if v.run_id == mlflow_run_id:
                client.set_registered_model_alias(name, "production", v.version)
                log.info("MLflow: %s version %s -> alias 'production'", name, v.version)
                return
    except Exception as e:  # tracking is useful, not critical: never block a promotion on it
        log.warning("could not set MLflow alias: %s", e)
