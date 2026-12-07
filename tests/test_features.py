import numpy as np
import pandas as pd
import pytest

from smart_agri import features as F
from smart_agri.data.moa_prices import load_prices
from smart_agri.data.weather import load_weather
from tests.conftest import small_config
from tests.make_demo_artifacts import write_raw


def test_weekly_price_is_volume_weighted_and_drops_incomplete_week():
    prices = pd.DataFrame({
        "crop": "cabbage",
        "trade_date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-08"]),
        "market_name": ["a", "b", "a"],
        "price_avg": [10.0, 20.0, 30.0],
        "volume_kg": [300.0, 100.0, 50.0],
    })
    wp = F.weekly_prices(prices, as_of=pd.Timestamp("2024-01-10"))  # week of Jan 8 is incomplete
    assert len(wp) == 1
    assert wp["price"].iloc[0] == pytest.approx((10 * 300 + 20 * 100) / 400)
    assert wp["n_markets"].iloc[0] == 2


def test_features_never_use_the_future(tmp_path):
    """Changing prices after a cutoff must not change any feature before it."""
    cfg = small_config(tmp_path)
    write_raw(cfg, start="2019-01-01")
    prices, weather = load_prices(cfg), load_weather(cfg)
    ww = F.weekly_weather(weather, cfg)
    base = F.build_features(F.weekly_prices(prices), ww, cfg)

    cutoff = pd.Timestamp("2022-06-06")
    tampered = prices.copy()
    later = tampered["trade_date"] >= cutoff
    tampered.loc[later, "price_avg"] *= 5
    tampered.loc[later, "volume_kg"] *= 0.1
    changed = F.build_features(F.weekly_prices(tampered), ww, cfg)

    cols = [c for c in F.FEATURES if c != "crop"]
    a = base[base["week"] < cutoff].set_index(["crop", "week"])[cols]
    b = changed[changed["week"] < cutoff].set_index(["crop", "week"])[cols]
    pd.testing.assert_frame_equal(a, b)
    # ...while the target just before the cutoff legitimately sees the change.
    assert not np.allclose(base[base["week"] < cutoff]["target"].tail(1), changed[changed["week"] < cutoff]["target"].tail(1))
