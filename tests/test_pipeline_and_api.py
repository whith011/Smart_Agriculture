"""End to end on synthetic data: prepare -> train (MLflow) -> promote -> monitor -> API."""

import json

import pytest
from fastapi.testclient import TestClient

from smart_agri.model_bundle import PriceModel


def test_training_beats_naive_and_is_tracked(built):
    meta = PriceModel(built.production_dir).meta
    m = meta["metrics"]
    assert m["skill_vs_naive"] > 0, m
    assert 0.5 < m["interval_coverage"] <= 1.0
    assert meta["mlflow_run_id"], "run should be logged to MLflow"
    assert meta["data_version"]
    import mlflow

    mlflow.set_tracking_uri(built.mlflow_uri())
    run = mlflow.get_run(meta["mlflow_run_id"])
    assert run.data.tags["data_version"] == meta["data_version"]
    assert "mae_model" in run.data.metrics


def test_promotion_gate_rejects_a_bad_model(built):
    from smart_agri.registry import promote

    cfg = built
    cfg.raw["promotion"]["min_skill"] = 0.99  # impossible bar
    try:
        d = promote(cfg)
    finally:
        cfg.raw["promotion"]["min_skill"] = 0.02
    assert d["promoted"] is False and d["reasons"]
    log = (cfg.models_dir / "promotion_log.jsonl").read_text().splitlines()
    assert json.loads(log[-1])["promoted"] is False


def test_monitoring_report(built):
    from smart_agri.monitoring import monitor

    r = monitor(built)
    assert set(r) >= {"psi", "recent_performance", "alerts"}
    assert (built.processed_dir / "monitoring_report.json").exists()


@pytest.fixture()
def client(built, monkeypatch):
    monkeypatch.setenv("SMART_AGRI_CONFIG", str(built.root / "config.yaml"))
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    from smart_agri.serving.app import app

    with TestClient(app) as c:
        yield c


def test_health_and_model_card(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"]
    card = client.get("/model").json()
    assert card["metrics"]["n"] > 0


def test_forecasts(client):
    all_ = client.get("/forecast").json()
    assert {f["crop"] for f in all_} == {"cabbage", "banana"}
    f = client.get("/forecast/cabbage").json()
    assert f["low_price"] <= f["forecast_price"] <= f["high_price"]
    assert client.get("/forecast/durian").status_code == 404


def test_recommend(client):
    r = client.get("/recommend", params={"county": "yunlin"}).json()
    assert [x["rank"] for x in r["recommendations"]] == [1, 2]
    measured = client.get("/recommend", params={"county": "yunlin", "ph": 5.0}).json()
    assert measured["recommendations"][0]["suitability"]["inputs"]["ph_source"] == "measured"
    assert client.get("/recommend", params={"county": "atlantis"}).status_code == 404
    assert client.get("/recommend", params={"county": "yunlin", "ph": 14}).status_code == 422


def test_predict_what_if(client):
    r = client.post("/predict", json={"crop": "banana", "price": 30, "features": {"rain_max_day_2w": 300}})
    assert r.status_code == 200, r.text
    assert r.json()["forecast_price"] > 0
    bad = client.post("/predict", json={"crop": "banana", "price": 30, "features": {"moon_phase": 1}})
    assert bad.status_code == 422


def test_ask_without_index_is_a_clear_503(client):
    r = client.post("/ask", json={"question": "高麗菜什麼時候種?"})
    assert r.status_code == 503
    assert "rag" in r.json()["detail"].lower() or "index" in r.json()["detail"].lower()


def test_admin_reload_is_off_without_token(client):
    assert client.post("/admin/reload").status_code == 404


def test_predictions_are_logged(client, built):
    client.get("/forecast/banana")
    logs = list((built.data_dir / "predictions").glob("*.jsonl"))
    assert logs and "banana" in logs[0].read_text(encoding="utf-8")
