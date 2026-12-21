"""Prometheus 지표 /metrics 시험. 담당: 박은서."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from serving import model_store, predict
from tests.predict_cases import GOOD, MID, make_model, with_


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ALERT_LOG", str(tmp_path / "alerts.jsonl"))
    monkeypatch.setenv("HOLD_LOG", str(tmp_path / "holds.jsonl"))
    monkeypatch.delenv("ALERT_WEBHOOK_RISK", raising=False)
    for key, value in {"model": make_model(), "version": 5, "threshold": 0.0, "run_id": "run-test"}.items():
        monkeypatch.setitem(model_store._state, key, value)
    app = FastAPI()
    app.include_router(predict.router)  # app.py 와 같은 방식: predict.router 만 붙이면 /metrics 도 생긴다
    return TestClient(app)


def count(status, decision):
    return REGISTRY.get_sample_value("bosch_predict_requests_total", {"status": status, "decision": decision}) or 0.0


def duration_count(status):
    return REGISTRY.get_sample_value("bosch_predict_request_duration_seconds_count", {"status": status}) or 0.0


def test_metrics_endpoint_is_prometheus_text(client):
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    assert "bosch_predict_requests_total" in r.text and "bosch_predict_request_duration_seconds" in r.text


def test_predict_requests_are_counted_by_status_and_decision(client):
    before = {k: count(*k) for k in [("200", "RECHECK"), ("422", "none"), ("503", "none")]}
    before_time = duration_count("200")
    assert client.post("/predict", json=GOOD).json()["decision"] == "RECHECK"  # 기준 0 -> 모두 재검사
    assert client.post("/predict", json=with_(cutoff="x")).status_code == 422
    assert client.post("/predict", json=MID).status_code == 503  # 중간 지점 모델 없음
    assert count("200", "RECHECK") == before[("200", "RECHECK")] + 1
    assert count("422", "none") == before[("422", "none")] + 1
    assert count("503", "none") == before[("503", "none")] + 1
    assert duration_count("200") == before_time + 1


def test_metrics_request_itself_is_not_counted(client):
    total = sum(count(s, d) for s in ("200", "422", "503") for d in ("RECHECK", "PASS", "HOLD", "none"))
    client.get("/metrics")
    assert sum(count(s, d) for s in ("200", "422", "503") for d in ("RECHECK", "PASS", "HOLD", "none")) == total


def test_label_combinations_exist_from_start():
    """요청이 오기 전부터 라벨 조합이 0으로 있어야 Prometheus 가 첫 증가량을 센다(황유민 님 요청)."""
    for decision in ("PASS", "RECHECK", "HOLD"):
        assert REGISTRY.get_sample_value("bosch_predict_requests_total", {"status": "200", "decision": decision}) is not None
    for status in ("422", "503", "500"):
        assert REGISTRY.get_sample_value("bosch_predict_requests_total", {"status": status, "decision": "none"}) is not None
    for status in ("200", "422", "503", "500"):
        assert duration_count(status) is not None
        assert REGISTRY.get_sample_value("bosch_predict_request_duration_seconds_count", {"status": status}) is not None
