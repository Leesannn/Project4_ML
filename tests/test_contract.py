"""판정 이름·응답 모양(contract)과 /predict 뒤 알림(after_predict) 시험. 담당: 김형준.

실행: python -m pytest tests/test_contract.py -q
"""
import json

import pytest

from serving import alerts
from serving.contract import Decision, PredictResponse, decide


@pytest.fixture()
def log(tmp_path, monkeypatch):
    monkeypatch.setenv("ALERT_LOG", str(tmp_path / "alerts.jsonl"))
    monkeypatch.delenv("ALERT_WEBHOOK_RISK", raising=False)
    p = tmp_path / "alerts.jsonl"
    return lambda: [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_decide():
    assert decide(0.9, 0.5) is Decision.RECHECK
    assert decide(0.5, 0.5) is Decision.RECHECK  # 기준 점수와 같으면 재검사
    assert decide(0.1, 0.5) is Decision.PASS
    assert decide(None, 0.5) is Decision.HOLD
    assert decide(0.9, None) is Decision.HOLD      # 기준 점수가 없으면 믿을 수 없음
    assert decide(0.9, 0.5, hold_reason="피드 형식 오류") is Decision.HOLD


def test_response_label_and_json():
    r = PredictResponse(part_id="1234", checkpoint="l3_entry", score=0.8, threshold=0.5,
                        decision=decide(0.8, 0.5), model_version=2)
    j = r.model_dump(mode="json")
    assert j["decision"] == "RECHECK" and j["decision_label"] == "재검사" and j["predicted_at"]


def test_after_predict_by_decision(log):
    base = dict(part_id="1", checkpoint="l3_entry", threshold=0.5, model_version=3)
    alerts.after_predict(PredictResponse(**base, score=0.1, decision="PASS"))
    assert log() == []  # 통과는 알리지 않음
    alerts.after_predict(PredictResponse(**base, score=0.9, decision="RECHECK"))
    alerts.after_predict({**base, "part_id": "2", "score": None, "decision": "HOLD", "reason": "피드 형식 오류"})
    risk, hold = log()
    assert (risk["channel"], risk["kind"], risk["target"], risk["decision"]) == ("risk", "defect_risk", "1", "RECHECK")
    assert risk["checkpoint"] == "l3_entry" and risk["threshold"] == 0.5 and risk["model_version"] == 3
    assert (hold["kind"], hold["target"], hold["reason"]) == ("defect_hold", "2", "피드 형식 오류")


def test_predict_wiring_example(log):
    """박은서의 predict.py가 쓸 모양: 판정 → 응답 → 백그라운드 알림. (가짜 모델로 연결만 확인)"""
    from fastapi import BackgroundTasks, FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: dict, bg: BackgroundTasks):
        score, threshold, version = body["x"], 0.5, 7  # 실제로는 model_store.bundle()과 model.predict_proba
        resp = PredictResponse(part_id=body["Id"], checkpoint=body["checkpoint"], score=score,
                               threshold=threshold, decision=decide(score, threshold), model_version=version)
        bg.add_task(alerts.after_predict, resp)
        return resp

    with TestClient(app) as c:
        r = c.post("/predict", json={"Id": "77", "checkpoint": "l3_entry", "x": 0.7}).json()
    assert r["decision"] == "RECHECK" and r["model_version"] == 7
    assert [a["target"] for a in log()] == ["77"]
