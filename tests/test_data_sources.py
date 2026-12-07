from datetime import date

import pytest

from smart_agri.data import moa_prices as M
from smart_agri.data.soil import parse_response


def test_roc_dates_round_trip():
    assert M.to_roc(date(2024, 1, 2)) == "113.01.02"
    assert M.parse_roc("113.01.02") == date(2024, 1, 2)
    assert M.parse_roc("1130102") == date(2024, 1, 2)
    assert M.parse_roc("99.12.31") == date(2010, 12, 31)
    with pytest.raises(ValueError):
        M.parse_roc("2024-01-02")


def _row(name, code="31", price=10.0, vol=100.0, day="113.01.02"):
    return {"交易日期": day, "種類代碼": "N04", "作物代號": code, "作物名稱": name, "市場代號": "104",
            "市場名稱": "台北二", "上價": price, "中價": price, "下價": price, "平均價": price, "交易量": vol}


def test_to_frame_keeps_only_exact_crop_and_real_trades():
    rows = [_row("甘藍-初秋"), _row("球莖甘藍"), _row("休市", code="rest"), _row("甘藍-初秋", price=0.0, day="113.01.03")]
    df = M.to_frame(rows, "甘藍-初秋")
    assert len(df) == 1
    assert df["trade_date"].iloc[0].date() == date(2024, 1, 2)
    assert df["price_avg"].iloc[0] == 10.0


class FakeSession:
    """Pretends to be the MOA API: refuses windows longer than 10 days."""

    def __init__(self):
        self.calls = []

    def get(self, url, params, timeout):
        start, end = M.parse_roc(params["StartDate"]), M.parse_roc(params["EndDate"])
        self.calls.append((start, end))
        payload = [{"errMsg": "too many"}] if (end - start).days > 10 else [_row(params["Crop"])]

        class R:
            def raise_for_status(self):
                pass

            def json(self):
                return payload

        return R()


def test_fetch_range_splits_windows_that_hit_the_row_cap():
    s = FakeSession()
    rows = M.fetch_range(s, "香蕉", date(2024, 1, 1), date(2024, 2, 29), window_days=60, pause=0)
    ok_calls = [(a, b) for a, b in s.calls if (b - a).days <= 10]
    assert len(rows) == len(ok_calls)
    covered = sorted(ok_calls)
    assert covered[0][0] == date(2024, 1, 1) and covered[-1][1] == date(2024, 2, 29)
    for (_, b), (a, _) in zip(covered, covered[1:], strict=False):
        assert (a - b).days == 1  # no gaps, no overlaps


def test_soilgrids_units_are_converted_and_depth_weighted():
    payload = {"properties": {"layers": [
        {"name": "phh2o", "unit_measure": {"d_factor": 10},
         "depths": [{"label": "0-5cm", "values": {"mean": 60}}, {"label": "5-15cm", "values": {"mean": 63}},
                    {"label": "15-30cm", "values": {"mean": 66}}]},
        {"name": "nitrogen", "unit_measure": {"d_factor": 100},
         "depths": [{"label": "0-5cm", "values": {"mean": None}}]},
    ]}}
    out = parse_response(payload)
    assert out["ph"] == pytest.approx((6.0 * 5 + 6.3 * 10 + 6.6 * 15) / 30)
    assert out["nitrogen_g_kg"] is None
