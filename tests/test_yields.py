import numpy as np
import pandas as pd
import pytest

from smart_agri.yields import load_yields, train_yield
from tests.conftest import small_config
from tests.make_demo_artifacts import write_raw


def test_yield_slot_trains_on_a_yearbook_shaped_csv(tmp_path):
    cfg = small_config(tmp_path)
    write_raw(cfg, start="2016-01-01")
    rng = np.random.default_rng(0)
    rows = [{"year": y, "county": c, "crop": k, "harvested_area_ha": 1000.0,
             "production_t": 1000.0 * (30 if k == "cabbage" else 25) * rng.uniform(0.8, 1.2)}
            for y in range(2016, 2025) for c in cfg.counties for k in cfg.crops]
    path = tmp_path / "yields.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    out = train_yield(cfg, path)
    assert out["test_year"] == 2024 and out["mae_t_ha"] < 10


def test_yield_csv_with_unknown_ids_is_rejected(tmp_path):
    cfg = small_config(tmp_path)
    path = tmp_path / "bad.csv"
    pd.DataFrame([{"year": 2022, "county": "雲林縣", "crop": "cabbage", "harvested_area_ha": 1,
                   "production_t": 1}]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="config.yaml ids"):
        load_yields(path, cfg)
