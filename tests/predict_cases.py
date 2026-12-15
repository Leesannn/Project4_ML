"""/predict 시험 재료: 작은 시험용 모델과 요청 예시. 담당: 박은서.

자동 시험(tests/test_predict.py)과 증빙 스크립트(tools/predict_evidence.py)가 같이 쓴다.
요청 모양은 설호현 님 sample_requests 와 같다: part_id, checkpoint, cutoff, records(원본 열 이름 -> 값).
진짜 부품 요청은 PC에서 `python -m bosch_analysis.sample_requests --data-dir ...` 로 만든다(데이터라 git 금지).
"""
import copy

import numpy as np
from sklearn.ensemble import RandomForestClassifier

STATIONS = ["L0_S0", "L1_S24", "L2_S26", "L3_S29", "L3_S33"]
SPEC = {
    "process_names": [f"{s}_{k}" for s in STATIONS for k in ("count", "first_offset", "last_offset")],
    "numeric_names": ["L0_S0_F0", "L0_S0_F2", "L1_S24_F1", "L3_S29_F3"],
}


def make_model(seed=0):
    """입력 열 목록(bosch_inputs)을 붙인 작은 랜덤포레스트. 진짜 모델도 이렇게 열 목록을 붙여 등록하면 된다."""
    from bosch_retrain.common import tree_inputs

    rng = np.random.default_rng(seed)
    n = 400
    process = rng.uniform(0, 3, size=(n, len(SPEC["process_names"]))).astype("float32")
    numeric = rng.normal(size=(n, len(SPEC["numeric_names"]))).astype("float32")
    numeric[rng.random(numeric.shape) < 0.5] = np.nan
    x, _ = tree_inputs(process, numeric, SPEC["process_names"])
    y = (np.nan_to_num(numeric[:, 0]) > 0.8).astype(int)
    model = RandomForestClassifier(n_estimators=20, max_depth=4, random_state=seed).fit(x, y)
    model.bosch_inputs = SPEC
    return model


GOOD = {
    "part_id": 1234,
    "checkpoint": "l3_entry",
    "cutoff": 1360.52,
    "records": {
        "L0_S0_D1": 1300.1, "L0_S0_D3": 1300.1, "L0_S0_F0": 0.03, "L0_S0_F2": None,
        "L1_S24_D5": 1340.2, "L1_S24_F1": -0.1,
    },
}
MID = {**copy.deepcopy(GOOD), "checkpoint": "l3_mid", "cutoff": 1361.0,
       "records": {**GOOD["records"], "L3_S29_D3": 1360.52, "L3_S29_F3": 0.2}}


def with_(base=GOOD, **changes):
    body = copy.deepcopy(base)
    for k, v in changes.items():
        if v is ...:
            body.pop(k)
        else:
            body[k] = v
    return body


def with_records(base=GOOD, **changes):
    body = copy.deepcopy(base)
    for k, v in changes.items():
        if v is ...:
            body["records"].pop(k)
        else:
            body["records"][k] = v
    return body


# S2: 요청 모양이 틀려 422로 거절해야 하는 것 (이름, 요청, 문제가 있어야 하는 칸)
REJECT_CASES = [
    ("부품 번호 없음", with_(part_id=...), "part_id"),
    ("지점 이름 없음", with_(checkpoint=...), "checkpoint"),
    ("지점 시각 없음", with_(cutoff=...), "cutoff"),
    ("기록 칸 없음", with_(records=...), "records"),
    ("부품 번호가 글자", with_(part_id="A-4"), "part_id"),
    ("부품 번호가 음수", with_(part_id=-1), "part_id"),
    ("모르는 지점 이름", with_(checkpoint="first_line_end"), "checkpoint"),
    ("지점 시각이 글자", with_(cutoff="어제"), "cutoff"),
    ("지점 시각이 글자로 된 숫자", with_(cutoff="1360.52"), "cutoff"),
    ("기록이 {열: 값} 모양이 아님", with_(records=[1, 2, 3]), "records"),
    ("지점 시각과 같은 기록 (설호현 님 late_record 시험과 같음)",
     with_records(MID, **{"L3_S33_D1": 1361.0}), "records"),
    ("지점 시각보다 늦은 기록", with_records(**{"L2_S26_D10": 1400.0}), "records"),
    ("정해지지 않은 칸", with_(partid=4), "partid"),
]

# S3: 모양은 맞지만 기록 내용이 깨진 것 -> HOLD (이름, 요청, 이유에 들어 있어야 하는 말)
HOLD_CASES = [
    ("측정값이 글자", with_records(L0_S0_F0="high"), "숫자가 아님"),
    ("날짜가 글자", with_records(L1_S24_D5="오후 3시"), "숫자가 아님"),
    ("열 이름 형식이 깨짐", with_records(**{"L0-S0-F0": 0.1}), "열 이름 형식"),
    ("측정값만 있고 그 스테이션 날짜가 없음", with_records(L0_S0_D1=..., L0_S0_D3=...), "날짜 피드 끊김"),
    ("L3 진입 지점에 L3 기록", with_records(L3_S29_D3=1350.0), "L3 기록이 들어옴"),
    ("모델이 모르는 열", with_records(L0_S0_F999=0.5), "모델이 모르는 열"),
]

# 정상 빈칸: 거절도 HOLD도 하면 안 되는 것
OK_CASES = [
    ("측정값 일부가 null (원래 비어 있는 칸)", GOOD),
    ("측정값이 하나도 없음", with_records(L0_S0_F0=..., L0_S0_F2=..., L1_S24_F1=...)),
    ("기록이 아예 없음 (L3에서 바로 시작하는 부품의 L3 직전 라인 끝)",
     with_(checkpoint="prior_line_end", records={})),
    ("부품 번호가 숫자 글자", with_(part_id="1234")),
    ("L3 직전 라인 끝 지점", with_(checkpoint="prior_line_end", cutoff=1340.21)),
]
