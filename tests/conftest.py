from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from smart_agri.config import REPO_ROOT, Config, load_config


def small_config(tmp: Path, **model_overrides) -> Config:
    """The real config.yaml, cut down to 2 crops / 4 counties and fast training."""
    raw = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["crops"] = {k: raw["crops"][k] for k in ("cabbage", "banana")}
    keep = {c for crop in raw["crops"].values() for c in crop["producing_counties"]}
    raw["counties"] = {k: v for k, v in raw["counties"].items() if k in keep}
    raw["paths"] = {k: str(tmp / v) for k, v in raw["paths"].items()}
    raw["mlflow"]["tracking_uri"] = "sqlite:///" + (tmp / "mlflow.db").as_posix()
    raw["ingest"]["end_date"] = "2024-12-31"
    raw["model"]["lightgbm"].update(num_boost_round=300, early_stopping_rounds=30)
    raw["model"].update(model_overrides)
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return load_config(path)


@pytest.fixture(scope="session")
def built(tmp_path_factory) -> Config:
    """Synthetic data -> prepare -> train (with MLflow) -> promote, once per test run."""
    from tests.make_demo_artifacts import build

    cfg = small_config(tmp_path_factory.mktemp("pipeline"))
    build(cfg, track=True)
    return cfg
