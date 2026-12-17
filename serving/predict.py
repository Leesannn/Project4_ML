"""예측 기능: POST /predict. 담당: 박은서 (WBS S1 뼈대, S2 잘못된 입력 거절, S3 정상 빈칸과 피드 오류 구분).

요청 (설호현 님과 약속, analysis/d1_handoff.md 4절):
    {"part_id": 1234, "checkpoint": "l3_entry", "cutoff": 1360.52,
     "records": {"L0_S0_D1": 1300.1, "L0_S0_F0": 0.03, ...}}     # 원본 열 이름 -> 값, cutoff보다 앞선 기록만

응답: serving.contract.PredictResponse (김형준 님과 약속). 판정은 contract.decide()로 정한다.

판정 흐름
    1. 요청 모양이 틀림 (부품 번호·지점·지점 시각 없음, 숫자 칸에 글자, 지점 이름 모름,
       cutoff와 같거나 늦은 기록)                                     -> 422, 점수 안 매김 (S2)
    2. 모델이 아직 없음                                                -> 503
    3. 모양은 맞지만 기록 내용이 깨짐 (피드 오류)                      -> HOLD + logs/holds.jsonl 기록 (S3)
       값이 null이거나 열이 아예 없는 것은 정상 빈칸이라 그대로 점수를 매긴다.
    4. 점수 >= 기준 점수 -> RECHECK, 아니면 PASS. 기준 점수가 없으면 HOLD.
    응답 직후 alerts.after_predict 가 RECHECK·HOLD 알림을 백그라운드로 보낸다.

모델은 직접 불러오지 않고 model_store.bundle() 만 쓴다(/model 과 같은 버전을 보도록).
"""
import inspect
import json
import math
import os
import re
import threading
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, field_validator

from serving import alerts, model_store
from serving.contract import Decision, PredictResponse, decide

# ---------------------------------------------------------------------------
# 1. 약속: 지점 -> 모델 이름 (설호현 님 답변 2026-12-14)
# ---------------------------------------------------------------------------

MODEL_FOR_CHECKPOINT = {
    "prior_line_end": "bosch-l3-risk",  # L3 직전 라인 끝: L3 진입과 같은 정보, 같은 모델
    "l3_entry": "bosch-l3-risk",
    "l3_mid": "bosch-l3-mid-risk",
}
Checkpoint = Literal["prior_line_end", "l3_entry", "l3_mid"]
BEFORE_L3 = ("prior_line_end", "l3_entry")  # L3 기록이 있으면 안 되는 지점

COLUMN = re.compile(r"^(L[0-3]_S\d{1,2})_([DF])(\d+)$")  # 원본 열 이름: 스테이션_D번호(날짜) / _F번호(측정값)
PROCESS_NAME = re.compile(r"^(L[0-3]_S\d{1,2})_(count|first_offset|last_offset)$")
MAX_RECORDS = 5000  # 원본은 날짜 1,156열 + 측정값 968열. 이보다 많으면 모양이 깨진 요청
HOLD_LOG_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# 2. 요청 모양 (S2: 틀리면 422)
# ---------------------------------------------------------------------------

_STRICT_NUM = dict(strict=True, allow_inf_nan=False)


def _as_number(value):
    """records 값이 숫자면 float, 아니면 None. bool은 숫자로 치지 않는다."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    part_id: int | str = Field(..., examples=[1234], description="부품 번호 (원본 Id). 0 이상의 정수 또는 숫자 글자")
    checkpoint: Checkpoint = Field(..., examples=["l3_entry"],
                                   description="예측 지점: prior_line_end / l3_entry / l3_mid")
    cutoff: float = Field(..., ge=0, examples=[1360.52], description="지점 시각. 이보다 엄격히 앞선 기록만 보낸다",
                          **_STRICT_NUM)
    records: dict[str, Any] = Field(..., max_length=MAX_RECORDS,
                                    description="원본 열 이름 -> 값. 날짜(_D)와 측정값(_F). 빈칸은 빼거나 null")

    @field_validator("part_id")
    @classmethod
    def _part_id_shape(cls, v):
        if isinstance(v, bool) or (isinstance(v, int) and v < 0) or (isinstance(v, str) and not v.isdigit()):
            raise ValueError("부품 번호는 0 이상의 정수여야 합니다")
        return v

    @field_validator("records")
    @classmethod
    def _no_record_at_or_after_cutoff(cls, records, info):
        """학습과 같은 누수 방지 규칙: 지점 시각과 같거나 늦은 날짜가 있으면 거절 (형준 님 약속: 422)."""
        cutoff = info.data.get("cutoff")
        if cutoff is None:
            return records
        late = []
        for column, value in records.items():
            m = COLUMN.match(column)
            t = _as_number(value)
            if m and m.group(2) == "D" and t is not None and round(t, 2) >= round(cutoff, 2):
                late.append(f"{column}={value}")
        if late:
            raise ValueError(f"지점 시각 {cutoff}과 같거나 늦은 기록이 있습니다 (지점 시각보다 앞선 기록만 보내야 함): "
                             f"{late[:5]}")
        return records


# ---------------------------------------------------------------------------
# 3. 피드 오류 찾기 (S3: 거절하지 않고 HOLD로 사람 검사에 넘김)
# ---------------------------------------------------------------------------


def find_feed_problems(req: PredictRequest, spec: dict | None) -> list[str]:
    """정상 빈칸(null, 열 없음)은 문제가 아니다. 통로가 끊기거나 형식이 깨진 흔적만 찾는다."""
    problems = []
    bad_name, bad_value, l3_early = [], [], []
    stations_with_date = set()
    for column, value in req.records.items():
        m = COLUMN.match(column)
        if not m:
            bad_name.append(column)
            continue
        if value is None:
            continue  # 정상 빈칸
        if _as_number(value) is None:
            bad_value.append(f"{column}={value!r}")
            continue
        if m.group(2) == "D":
            stations_with_date.add(m.group(1))
        if req.checkpoint in BEFORE_L3 and m.group(1).startswith("L3_"):
            l3_early.append(column)
    if bad_name:
        problems.append(f"열 이름 형식이 깨짐: {bad_name[:5]}")
    if bad_value:
        problems.append(f"값이 숫자가 아님(글자·NaN·무한대 등): {bad_value[:5]}")
    if l3_early:
        problems.append(f"L3에 들어가기 전 지점({req.checkpoint})인데 L3 기록이 들어옴: {l3_early[:5]}")

    # 측정값은 그 스테이션 날짜가 모두 지점 시각보다 앞설 때만 보낸다(d1_handoff 2절).
    # 날짜가 하나도 없는 스테이션의 측정값은 날짜 통로가 끊긴 것이다.
    orphan = [c for c, v in req.records.items()
              if (m := COLUMN.match(c)) and m.group(2) == "F" and _as_number(v) is not None
              and m.group(1) not in stations_with_date]
    if orphan:
        problems.append(f"측정값만 있고 그 스테이션 날짜가 없음(날짜 피드 끊김): {orphan[:5]}")

    if spec is not None:
        known_stations = {PROCESS_NAME.match(n).group(1) for n in spec["process_names"] if PROCESS_NAME.match(n)}
        known_numeric = set(spec["numeric_names"])
        unknown = [c for c in req.records if (m := COLUMN.match(c)) and (
            (m.group(2) == "D" and m.group(1) not in known_stations) or (m.group(2) == "F" and c not in known_numeric))]
        if unknown:
            problems.append(f"모델이 모르는 열(이 지점에서 올 수 없는 기록): {unknown[:5]}")
    return problems


def write_hold_log(resp: PredictResponse, problems: list[str]) -> None:
    """HOLD는 사람 검사로 넘긴다는 기록을 남긴다(분담표 S3 완료 기준). 알림은 alerts.after_predict 가 따로 보낸다."""
    path = os.getenv("HOLD_LOG", "logs/holds.jsonl")
    rec = {"ts": resp.predicted_at, "part_id": resp.part_id, "checkpoint": resp.checkpoint, "cutoff": resp.cutoff,
           "decision": "HOLD", "action": "판정 보류 · 사람 검사로 이관", "problems": problems,
           "model_version": resp.model_version}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with HOLD_LOG_LOCK, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 4. 모델 고르기와 입력 만들기
# ---------------------------------------------------------------------------


def get_bundle(checkpoint: str):
    """지점에 맞는 모델을 model_store 에서 꺼낸다. (bundle, 모델 이름) 또는 (None, 모델 이름).

    model_store.bundle() 은 지금 bosch-l3-risk 하나만 들고 있다. bundle(name=...) 을 받게 되면 그대로 쓴다.
    L3 중간 모델이 아직 연결되지 않았으면 None -> HOLD.
    """
    name = MODEL_FOR_CHECKPOINT[checkpoint]
    try:
        if "name" in inspect.signature(model_store.bundle).parameters:
            return model_store.bundle(name=name), name
        if name == model_store.MODEL_NAME:
            return model_store.bundle(), name
        return None, name
    except model_store.ModelNotLoaded as e:
        raise HTTPException(status_code=503, detail={"message": f"모델({name})을 아직 불러오지 못했습니다",
                                                     "error": str(e)})


def feature_spec(model) -> dict | None:
    """학습 때 쓴 입력 열 순서. 모델을 등록할 때 model.bosch_inputs = {"process_names": [...],
    "numeric_names": [...]} 로 붙여 두면(같이 저장됨) 서빙이 같은 순서로 입력을 만든다."""
    spec = getattr(model, "bosch_inputs", None)
    if spec and spec.get("process_names") is not None and spec.get("numeric_names") is not None:
        return spec
    return None


def build_row(records: dict, spec: dict):
    """원본 기록 -> 학습과 같은 입력 한 줄 (bosch_retrain.common.tree_inputs 와 같은 인코딩).

    공정 기록: 스테이션마다 날짜 개수, 첫·마지막 날짜의 상대 시각(부품 첫 기록 기준, 소수 둘째 자리)
    측정값: 그대로. 빈칸은 0 + 관측여부 열.
    """
    from bosch_retrain.common import tree_inputs

    times: dict[str, list[float]] = {}
    for column, value in records.items():
        m = COLUMN.match(column)
        t = _as_number(value)
        if m and m.group(2) == "D" and t is not None:
            times.setdefault(m.group(1), []).append(t)
    start = min((t for ts in times.values() for t in ts), default=math.nan)
    process = np.full((1, len(spec["process_names"])), np.nan, dtype="float32")
    for i, name in enumerate(spec["process_names"]):
        m = PROCESS_NAME.match(name)
        ts = times.get(m.group(1), []) if m else []
        stat = m.group(2) if m else None
        if stat == "count":
            process[0, i] = len(ts)
        elif ts and stat == "first_offset":
            process[0, i] = np.round(min(ts) - start, 2)
        elif ts and stat == "last_offset":
            process[0, i] = np.round(max(ts) - start, 2)
    numeric = np.array([[_as_number(records.get(c)) if _as_number(records.get(c)) is not None else np.nan
                         for c in spec["numeric_names"]]], dtype="float32")
    matrix, _ = tree_inputs(process, numeric, spec["process_names"])
    return matrix


def build_fallback_row(records: dict, n_features: int):
    """입력 열 목록이 없는 모델(김형준 님 가짜 모델처럼 열 3개)용 간이 입력. 진짜 모델에는 쓰지 않는다."""
    nums = [v for v in (_as_number(x) for x in records.values()) if v is not None]
    n_dates = sum(1 for c in records if (m := COLUMN.match(c)) and m.group(2) == "D")
    base = [n_dates / 100, (len(nums) - n_dates) / 100, float(np.mean(nums)) / 1000 if nums else 0.0]
    row = (base + [0.0] * n_features)[:n_features]
    return np.array([row], dtype="float64")


# ---------------------------------------------------------------------------
# 5. 잘못된 요청은 "어느 칸이 왜 틀렸는지" 한글로 (app.py 를 고치지 않도록 라우터 안에서 처리)
# ---------------------------------------------------------------------------

_REASON_KO = {
    "missing": "꼭 필요한 값이 빠졌습니다",
    "extra_forbidden": "정해지지 않은 칸입니다 (이름 오타인지 확인)",
    "int_type": "정수여야 합니다",
    "float_type": "숫자여야 합니다 (글자로 된 숫자도 안 받음)",
    "finite_number": "NaN이나 무한대는 받지 않습니다",
    "greater_than_equal": "0 이상이어야 합니다",
    "literal_error": f"모르는 지점 이름입니다. {list(MODEL_FOR_CHECKPOINT)} 중 하나",
    "dict_type": "{열 이름: 값} 모양이어야 합니다",
    "model_type": "{...} 모양이어야 합니다",
    "too_long": f"기록이 너무 많습니다 (최대 {MAX_RECORDS}개)",
    "json_invalid": "JSON 형식이 깨졌습니다",
}


def describe_validation_errors(exc: RequestValidationError) -> list[dict]:
    problems, seen = [], set()
    for err in exc.errors():
        kind = err.get("type")
        loc = [] if kind == "json_invalid" else [str(x) for x in err.get("loc", ()) if x != "body"]
        # part_id: int | str 는 오류가 두 갈래로 나온다. 한 번만 보여 준다.
        if loc and loc[0] == "part_id":
            loc, kind = ["part_id"], "part_id"
        field = ".".join(loc) or "(요청 전체)"
        if field in seen:
            continue
        seen.add(field)
        reason = "부품 번호는 0 이상의 정수여야 합니다" if kind == "part_id" else _REASON_KO.get(kind)
        if reason is None:
            reason = str(err.get("msg", "")).removeprefix("Value error, ")
        problems.append({"field": field, "reason": reason, "got": err.get("input")})
    return problems


class _PredictRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def wrapped(request: Request):
            try:
                return await handler(request)
            except RequestValidationError as exc:
                return JSONResponse(status_code=422, content=jsonable_encoder(
                    {"error": "잘못된 요청이라 점수를 매기지 않았습니다", "problems": describe_validation_errors(exc)}))

        return wrapped


# ---------------------------------------------------------------------------
# 6. POST /predict
# ---------------------------------------------------------------------------

router = APIRouter(route_class=_PredictRoute, tags=["예측"])


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, bg: BackgroundTasks) -> PredictResponse:
    m, model_name = get_bundle(req.checkpoint)
    common = dict(part_id=str(req.part_id), checkpoint=req.checkpoint, cutoff=f"{req.cutoff:.2f}")

    if m is None:
        problems = [f"이 지점의 모델({model_name})이 아직 연결되지 않았습니다"]
        resp = PredictResponse(**common, decision=decide(None, None, problems[0]), reason=problems[0])
        write_hold_log(resp, problems)
        bg.add_task(alerts.after_predict, resp)
        return resp

    spec = feature_spec(m.model)
    problems = find_feed_problems(req, spec)
    if problems:
        resp = PredictResponse(**common, threshold=m.threshold, decision=Decision.HOLD,
                               reason="피드 오류: " + " / ".join(problems), model_version=m.version)
        write_hold_log(resp, problems)
        bg.add_task(alerts.after_predict, resp)
        return resp

    if spec is not None:
        x = build_row(req.records, spec)
        note = None
    else:
        x = build_fallback_row(req.records, int(getattr(m.model, "n_features_in_", 3)))
        note = "입력 열 목록이 없는 모델이라 간이 입력을 썼습니다(가짜 모델 시험용)"
    score = round(float(m.model.predict_proba(x)[:, 1][0]), 6)
    decision = decide(score, m.threshold)
    if decision is Decision.HOLD:
        reason = "재검사 기준 점수가 없어 판정을 보류합니다 (모델 태그 recheck_threshold 확인)"
    elif decision is Decision.RECHECK:
        reason = f"위험 점수 {score}가 기준 {m.threshold} 이상"
    else:
        reason = f"위험 점수 {score}가 기준 {m.threshold} 미만"
    if note:
        reason += f" · {note}"
    resp = PredictResponse(**common, score=score, threshold=m.threshold, decision=decision, reason=reason,
                           model_version=m.version)
    if decision is Decision.HOLD:
        write_hold_log(resp, [reason])
    bg.add_task(alerts.after_predict, resp)
    return resp
