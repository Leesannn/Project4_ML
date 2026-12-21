"""리플레이(S5) 시험: 작은 가짜 원본 CSV로 부품 고르기 → 지점별 요청 → 시간 순서 전송 → 기록. 담당: 박은서."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from serving import model_store, predict
from tests.predict_cases import make_model
from tools import replay

DATE_COLS = ["L0_S0_D1", "L0_S0_D3", "L1_S24_D5", "L2_S26_D7", "L3_S29_D9", "L3_S30_D11",
             "L3_S33_D13", "L3_S34_D15", "L3_S37_D17"]
NUM_COLS = ["L0_S0_F0", "L0_S0_F2", "L1_S24_F1", "L3_S29_F3"]
NAN = np.nan
#        Id: 날짜들(DATE_COLS 순서), 측정값들, 정답
PARTS = {
    10: ([1400.0, 1400.0, NAN, 1402.5, 1405.0, 1405.01, 1405.03, 1405.04, 1405.06], [0.1, NAN, NAN, 0.3], 1),
    11: ([1360.0, 1360.0, NAN, NAN, 1363.0, 1363.01, 1363.02, NAN, 1363.05], [0.2, 0.1, NAN, -0.2], 0),
    12: ([NAN, NAN, 1370.0, 1371.0, 1374.0, 1374.01, NAN, NAN, NAN], [NAN, NAN, 0.5, 0.0], 0),  # L3 중간 못 감
    13: ([1300.0, 1300.0, NAN, NAN, 1301.0, NAN, 1301.02, NAN, NAN], [0.0, 0.0, NAN, 0.0], 1),    # 구간 밖
    14: ([1380.0, 1380.0, NAN, NAN, NAN, NAN, NAN, NAN, NAN], [0.4, NAN, NAN, NAN], 0),          # L3 안 감
    15: ([NAN, NAN, NAN, NAN, 1390.0, 1390.01, 1390.02, NAN, NAN], [NAN, NAN, NAN, 0.7], 0),       # L3에서 시작
}


@pytest.fixture()
def data_dir(tmp_path):
    ids = list(PARTS)
    pd.DataFrame([[i, *PARTS[i][0]] for i in ids], columns=["Id", *DATE_COLS]).to_csv(
        tmp_path / "train_date.csv", index=False)
    pd.DataFrame([[i, *PARTS[i][1], PARTS[i][2]] for i in ids], columns=["Id", *NUM_COLS, "Response"]).to_csv(
        tmp_path / "train_numeric.csv", index=False)
    return tmp_path


@pytest.fixture()
def post(tmp_path, monkeypatch):
    monkeypatch.setenv("ALERT_LOG", str(tmp_path / "alerts.jsonl"))
    monkeypatch.setenv("HOLD_LOG", str(tmp_path / "holds.jsonl"))
    monkeypatch.delenv("ALERT_WEBHOOK_RISK", raising=False)
    model = make_model()
    for key, value in {"model": model, "version": 5, "threshold": 0.0, "run_id": "run-test"}.items():
        monkeypatch.setitem(model_store._state, key, value)
    # 200 응답을 기대하는 리플레이에는 L3 중간 지점 모델도 준비한다.
    mid_name = predict.MODEL_FOR_CHECKPOINT["l3_mid"]
    mid_state = {**model_store._state, "version": 6, "run_id": "run-mid-test"}
    monkeypatch.setitem(model_store._models, mid_name, mid_state)
    app = FastAPI()
    app.include_router(predict.router)
    client = TestClient(app)
    return lambda body: client.post("/predict", json=body)


def test_pick_parts_in_window_time_order(data_dir):
    assert list(replay.pick_parts(data_dir, 1356.08, None, 10)) == [11, 12, 15, 10]
    assert list(replay.pick_parts(data_dir, 1356.08, None, 2)) == [11, 12]


def test_replay_records_alert_point_and_remaining_time(data_dir, post):
    events = replay.events_from_data(data_dir, 1356.08, None, 10)
    assert len(events) == 4 * 3
    rows = replay.replay(events, post)
    assert all(r["ok"] for r in rows), [r for r in rows if not r["ok"]]
    assert [r["alert_time"] for r in rows] == sorted(r["alert_time"] for r in rows)  # 시간 순서
    for r in rows:
        assert all(k in r for k in replay.FIELDS)

    part10 = {r["checkpoint"]: r for r in rows if r["part_id"] == 10}
    # L3 직전 라인 끝: L0~L2 마지막 기록 1402.5 에 경보, 지점 시각 +0.01, 남은 시간 = 1405.06 - 1402.5
    assert part10["prior_line_end"]["alert_time"] == 1402.5 and part10["prior_line_end"]["cutoff"] == 1402.51
    assert part10["prior_line_end"]["remaining_time"] == pytest.approx(2.56)
    assert part10["prior_line_end"]["alert"] and part10["prior_line_end"]["decision"] == "RECHECK"
    assert part10["l3_entry"]["alert_time"] == 1405.0 and part10["l3_entry"]["remaining_time"] == pytest.approx(0.06)
    mid = part10["l3_mid"]
    assert mid["alert_time"] == 1405.03 and mid["model_version"] == 6
    # 부품 10의 L3 중간 기록에는 시험 모델이 모르는 스테이션이 들어 있다.
    assert mid["decision"] == "HOLD" and "피드 오류" in mid["reason"]
    # 같은 정보라 점수가 같다 (d1_handoff: 2번과 3번은 아는 정보가 같음)
    assert part10["prior_line_end"]["score"] == part10["l3_entry"]["score"]

    part12 = {r["checkpoint"]: r for r in rows if r["part_id"] == 12}
    assert part12["l3_mid"]["reached"] is False

    part15 = {r["checkpoint"]: r for r in rows if r["part_id"] == 15}
    assert part15["prior_line_end"]["reached"] is False and part15["prior_line_end"]["n_records"] == 0
    assert part15["prior_line_end"]["decision"] == "RECHECK"  # 기록이 없어도 정상 빈칸으로 점수

    summary = replay.summarize(rows)
    assert summary["unexpected"] == 0
    assert summary["by_checkpoint"]["l3_entry"] == {
        "parts": 4, "decisions": {"RECHECK": 4, "PASS": 0, "HOLD": 0}, "alerts": 4, "hold": 0,
        "defects": 1, "caught_defects": 1, "false_alarms": 3,
        "median_remaining_time_at_alert": pytest.approx(0.035)}  # 0.01, 0.02, 0.05, 0.06


def test_requests_dir_mode_with_reject_case(tmp_path, data_dir, post):
    """sample_requests 결과 폴더 모양: 정상 요청 + cutoff와 같은 시각 기록이 섞인 거절 요청."""
    from bosch_analysis.sample_requests import read_parts

    found, dg, ng = read_parts(data_dir, {10})
    events = replay.part_events(10, *found[10], dg, ng, label=1)
    folder = tmp_path / "req"
    folder.mkdir()
    expected = []
    for e in events:
        name = e["request"]["checkpoint"]
        (folder / f"main_defect__{name}.json").write_text(json.dumps(e["request"]))
        expected.append({"case": "main_defect", "label": 1, "part_id": 10, "checkpoint": name,
                         "cutoff": e["request"]["cutoff"], "expect": "accept",
                         **{k: e[k] for k in ("alert_time", "remaining_time", "remaining_stations", "reached")}})
    late = events[2]["request"] | {"records": {**events[2]["request"]["records"],
                                                "L3_S33_D13": events[2]["request"]["cutoff"]}}
    (folder / "late_record__l3_mid.json").write_text(json.dumps(late))
    expected.append({"case": "late_record", "part_id": 10, "checkpoint": "l3_mid", "cutoff": late["cutoff"],
                     "expect": "reject: a record is not before cutoff"})
    (folder / "expected.json").write_text(json.dumps(expected))

    rows = replay.replay(replay.events_from_requests_dir(folder), post)
    assert len(rows) == 4 and all(r["ok"] for r in rows)
    assert rows[-1]["status"] == 422 and rows[-1]["expect"] == "reject"


def test_test_split_runs_without_labels(data_dir, post):
    """마지막 확인용 Kaggle test 파일: 정답(Response) 열이 없고, 요약은 판정 개수만."""
    ids = [20, 21]
    rows_d = {20: [NAN, NAN, 1500.0, 1501.0, 1503.0, 1503.01, 1503.02, NAN, 1503.04],
              21: [1510.0, 1510.0, NAN, NAN, 1512.0, 1512.01, NAN, NAN, NAN]}
    rows_n = {20: [NAN, NAN, 0.3, 0.1], 21: [0.2, NAN, NAN, NAN]}
    pd.DataFrame([[i, *rows_d[i]] for i in ids], columns=["Id", *DATE_COLS]).to_csv(
        data_dir / "test_date.csv", index=False)
    pd.DataFrame([[i, *rows_n[i]] for i in ids], columns=["Id", *NUM_COLS]).to_csv(
        data_dir / "test_numeric.csv", index=False)

    assert replay.pick_parts(data_dir, 0, None, 10, split="test") == {20: None, 21: None}
    rows = replay.replay(replay.events_from_data(data_dir, 0, None, 10, split="test"), post)
    assert len(rows) == 6 and all(r["ok"] and r["label"] is None for r in rows)
    summary = replay.summarize(rows)
    assert summary["has_label"] is False
    entry = summary["by_checkpoint"]["l3_entry"]
    assert entry["decisions"] == {"RECHECK": 2, "PASS": 0, "HOLD": 0} and "caught_defects" not in entry
