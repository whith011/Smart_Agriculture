"""Load config.yaml into typed objects.

Every pipeline step and the API read the same file, so there is one place to
change crops, counties, dates and model settings. Set SMART_AGRI_CONFIG to use
another file (for example a smaller one in tests).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class County:
    id: str
    name_zh: str
    name_en: str
    lat: float
    lon: float


@dataclass(frozen=True)
class Crop:
    id: str
    moa_name: str
    name_en: str
    producing_counties: list[str]
    season_months: list[int]
    temp_c: list[float]
    season_rain_mm: list[float]
    ph: list[float]


@dataclass
class Config:
    root: Path
    raw: dict[str, Any]
    counties: dict[str, County] = field(default_factory=dict)
    crops: dict[str, Crop] = field(default_factory=dict)

    # ---- paths -------------------------------------------------------------
    def path(self, key: str) -> Path:
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else self.root / p

    @property
    def data_dir(self) -> Path:
        return self.path("data_dir")

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def models_dir(self) -> Path:
        return self.path("models_dir")

    @property
    def production_dir(self) -> Path:
        return self.models_dir / "production"

    # ---- sections ----------------------------------------------------------
    @property
    def ingest(self) -> dict[str, Any]:
        return self.raw["ingest"]

    @property
    def model(self) -> dict[str, Any]:
        return self.raw["model"]

    @property
    def mlflow(self) -> dict[str, Any]:
        return self.raw["mlflow"]

    @property
    def promotion(self) -> dict[str, Any]:
        return self.raw["promotion"]

    @property
    def monitoring(self) -> dict[str, Any]:
        return self.raw["monitoring"]

    @property
    def rag(self) -> dict[str, Any]:
        return self.raw["rag"]

    @property
    def start_date(self) -> date:
        return date.fromisoformat(str(self.ingest["start_date"]))

    @property
    def end_date(self) -> date:
        end = self.ingest.get("end_date")
        return date.fromisoformat(str(end)) if end else date.today()

    def mlflow_uri(self) -> str:
        uri = os.environ.get("MLFLOW_TRACKING_URI") or self.mlflow["tracking_uri"]
        # Make a relative sqlite path relative to the repo, not the shell's cwd.
        if uri.startswith("sqlite:///") and not Path(uri[len("sqlite:///"):]).is_absolute():
            uri = "sqlite:///" + (self.root / uri[len("sqlite:///"):]).as_posix()
        return uri

    def mlflow_artifact_location(self) -> str:
        """Where new experiments store artifacts (local folder, or e.g. s3://bucket/mlflow)."""
        loc = os.environ.get("SMART_AGRI_MLFLOW_ARTIFACTS") or self.mlflow.get("artifact_location", "mlartifacts")
        if "://" in loc:
            return loc
        p = Path(loc)
        return (p if p.is_absolute() else self.root / p).resolve().as_uri()


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path or os.environ.get("SMART_AGRI_CONFIG") or REPO_ROOT / "config.yaml")
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = Config(root=path.resolve().parent, raw=raw)
    for cid, c in raw["counties"].items():
        cfg.counties[cid] = County(id=cid, **c)
    for cid, c in raw["crops"].items():
        cfg.crops[cid] = Crop(id=cid, **c)
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    for crop in cfg.crops.values():
        for county in crop.producing_counties:
            if county not in cfg.counties:
                raise ValueError(f"crop {crop.id}: unknown producing county {county!r}")
        for name in ("temp_c", "season_rain_mm", "ph"):
            r = getattr(crop, name)
            if len(r) != 4 or list(r) != sorted(r):
                raise ValueError(f"crop {crop.id}: {name} must be 4 ascending numbers, got {r}")
        if not set(crop.season_months) <= set(range(1, 13)):
            raise ValueError(f"crop {crop.id}: season_months must be 1-12")
