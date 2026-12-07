import pandas as pd
import pytest

from smart_agri.config import load_config
from smart_agri.suitability import score_crop, trapezoid


@pytest.mark.parametrize("x,expected", [(4, 0), (5, 0.5), (6, 1), (7, 1), (8, 0.5), (9, 0), (None, None)])
def test_trapezoid(x, expected):
    assert trapezoid(x, [4, 6, 7, 9]) == expected


def test_lowest_factor_limits_the_score():
    crop = load_config().crops["pineapple"]  # likes acid soil, pH 4.5-5.5
    profile = pd.Series({**{f"temp_m{m:02d}": 25.0 for m in range(1, 13)},
                         **{f"rain_m{m:02d}": 150.0 for m in range(1, 13)}, "ph": 7.5})
    s = score_crop(profile, crop)
    assert s["limiting_factor"] == "ph"
    assert s["score"] == 0.0
    measured = score_crop(profile, crop, ph_override=5.0)
    assert measured["score"] == 1.0
    assert measured["limiting_factor"] is None
    assert measured["inputs"]["ph_source"] == "measured"


def test_repo_config_is_valid():
    cfg = load_config()
    assert len(cfg.crops) >= 5 and len(cfg.counties) >= 10
