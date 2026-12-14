# 박은서 님 요청에 대한 답 (김형준)

2026-12-14 · 코드: PR 병합 후 main (`serving/model_store.py`, `serving/contract.py`, `serving/alerts.py`)

## 1. 모델 불러오기 함수

```python
from serving import model_store

m = model_store.bundle()        # 모델이 아직 없으면 model_store.ModelNotLoaded 예외 → 503으로 돌려주세요
m.model                         # scikit-learn 모델 (predict_proba 사용)
m.version                       # int, champion 버전 번호 → 응답의 model_version
m.threshold                     # float 또는 None, 재검사 기준 점수(상위 5%)
m.run_id                        # MLflow run id
```

- 네 값은 한 번에 꺼내므로, 예측 도중에 `/reload`가 와도 모델과 버전이 서로 어긋나지 않습니다.
- 모델은 **직접 불러오지 마세요.** 서버가 시작될 때와 `/reload` 때 `model_store.load()`가 champion을 불러옵니다. `/model`과 `/predict`가 같은 버전을 보게 하려는 것입니다.
- 기준 점수는 champion 버전의 MLflow 태그 `recheck_threshold`에서 읽습니다. JY님이 모델을 등록할 때 이 이름으로 남기도록 요청할 예정입니다. 태그가 없으면 환경 변수 `RECHECK_THRESHOLD`를 쓰고, 그것도 없으면 None입니다. None이면 `decide()`가 HOLD를 냅니다.
- `serving/predict.py`에 `router = APIRouter()`만 만들면 `app.py`가 자동으로 붙입니다.

## 2. 응답 모양 (확정)

판정 이름은 **영어 코드**로 주고받고, 사람에게 보일 때만 한글 이름을 씁니다.

| 코드 | 한글 | 언제 |
|---|---|---|
| `RECHECK` | 재검사 | 점수 ≥ 기준 점수 |
| `PASS` | 통과 | 점수 < 기준 점수 |
| `HOLD` | 보류 | 입력이 이상하거나 기준 점수가 없어 점수를 믿을 수 없음 → 사람 검사로 넘김 |

`serving/contract.py`의 `PredictResponse`를 `response_model`로 쓰면 됩니다.

| 필드 | 형식 | 설명 |
|---|---|---|
| `part_id` | str | 부품 번호(Id) |
| `checkpoint` | str | 예측 지점 이름. `bosch_analysis.checkpoints`의 이름 그대로(`l3_entry`, `l3_mid` 등) |
| `cutoff` | str, 선택 | 이 시각까지의 기록만 씀 |
| `score` | float, 선택 | 위험 점수. HOLD면 비워도 됨 |
| `threshold` | float, 선택 | 재검사 기준 점수 |
| `decision` | `RECHECK`/`PASS`/`HOLD` | `decide(score, threshold, hold_reason)`로 정함 |
| `decision_label` | str | 자동으로 채워짐(재검사/통과/보류) |
| `reason` | str, 선택 | HOLD 이유 또는 설명 |
| `top_features` | list[str] | 점수를 올린 특징 상위 3개(선택) |
| `model_version` | int | `m.version` |
| `predicted_at` | str | 자동으로 채워짐(UTC) |

`cutoff`보다 늦은 기록이 들어와 **거절**하는 경우는 판정이 아니라 422 오류로 돌려주세요. 피드 형식이 깨졌거나 꼭 필요한 값이 빠진 경우는 HOLD로 응답하면 됩니다.

## 3. 알림 연결

응답을 만든 직후 아래 한 줄만 넣어 주세요. 응답을 늦추지 않도록 백그라운드로 보냅니다.

```python
from fastapi import APIRouter, BackgroundTasks
from serving import alerts, model_store
from serving.contract import PredictResponse, decide

router = APIRouter()

@router.post("/predict", response_model=PredictResponse)
def predict(body: ..., bg: BackgroundTasks):
    m = model_store.bundle()
    score = float(m.model.predict_proba(X)[:, 1][0])
    resp = PredictResponse(part_id=..., checkpoint=..., score=score, threshold=m.threshold,
                           decision=decide(score, m.threshold), model_version=m.version)
    bg.add_task(alerts.after_predict, resp)     # ← 이 한 줄
    return resp
```

| 판정 | 알림 |
|---|---|
| RECHECK | 불량 위험 채널, 종류 `defect_risk`, 조치 "L3 진입 전 재검사" |
| HOLD | 불량 위험 채널, 종류 `defect_hold`, 조치 "판정 보류 · 사람 검사로 이관" |
| PASS | 보내지 않음 |

알림에는 시각, 부품 번호, 점수, 판정, 기준 점수, 지점, 모델 버전이 들어갑니다. 채널 주소가 없으면 `logs/alerts.jsonl`에 기록만 남기므로, 주소가 없어도 시험할 수 있습니다.

같은 연결을 `tests/test_contract.py::test_predict_wiring_example`에서 가짜 점수로 확인해 두었습니다.
