# 예측 기능 /predict (박은서)

## 실행
```bash
pip install -r serving/requirements.txt
uvicorn serving.app:app --port 8000                     # 모델은 MLFLOW_TRACKING_URI 의 bosch-l3-risk@champion
python -m pytest tests/test_predict.py -q               # 자동 시험 (MLflow 없이)
python -m tools.predict_evidence run                    # 켜 둔 API에 시험 요청 26개 → evidence/predict/<시각>.json
```
도커: `docker build -f serving/Dockerfile -t bosch-serving:$(git rev-parse --short HEAD) .` → `docker run -p 8000:8000 -e MLFLOW_TRACKING_URI=... bosch-serving:<태그>`

## 요청과 응답
요청 (설호현 님 `bosch_analysis/sample_requests.py` 와 같은 모양):
```json
{"part_id": 1234, "checkpoint": "l3_entry", "cutoff": 1360.52,
 "records": {"L0_S0_D1": 1300.1, "L0_S0_F0": 0.03, "L1_S24_D5": 1340.2, "L1_S24_F1": -0.1}}
```
응답: `serving/contract.py` 의 `PredictResponse` (김형준 님). 판정 `RECHECK`/`PASS`/`HOLD`.

| 지점 `checkpoint` | 모델 |
|---|---|
| `prior_line_end`, `l3_entry` | `bosch-l3-risk` |
| `l3_mid` | `bosch-l3-mid-risk` (model_store 연결 전까지 HOLD) |

## 판정 흐름
| 상황 | 결과 |
|---|---|
| 부품 번호·지점·지점 시각·기록 칸 없음, 숫자 칸에 글자, 모르는 지점, **지점 시각과 같거나 늦은 기록** | 422 + 어느 칸이 왜 틀렸는지 |
| 모델을 아직 못 불러옴 | 503 |
| 피드 오류: 값이 숫자가 아님, 열 이름 형식 깨짐, 날짜 없이 측정값만 있음, L3 전 지점에 L3 기록, 모델이 모르는 열 | HOLD + `logs/holds.jsonl` + 불량 위험 채널 `defect_hold` 알림 |
| 기준 점수(`recheck_threshold` 태그)가 없음 | HOLD |
| 점수 ≥ 기준 / 미만 | RECHECK(알림) / PASS |

값이 null이거나 열이 아예 없는 것은 **정상 빈칸**이라 0 + 관측여부 열로 바꿔 점수를 매깁니다(학습과 같은 `tree_inputs`).

## 모델을 등록하는 분께 (JY 님, 설호현 님)
서빙이 학습과 같은 열 순서로 입력을 만들 수 있게, 등록 전에 열 목록을 모델에 붙여 주세요.
```python
model.bosch_inputs = {"process_names": names["process"], "numeric_names": names["numeric"]}  # 학습 때 쓴 순서
mlflow.sklearn.log_model(model, name="model", registered_model_name="bosch-l3-risk",
                         skops_trusted_types=["sklearn.tree._tree.Tree"])  # MLflow 3.18: 트리 모델은 이게 필요
client.set_model_version_tag("bosch-l3-risk", version, "recheck_threshold", "<검증 구간 상위 5% 점수>")
```
열 목록이 없는 모델(가짜 모델)은 간이 입력으로 점수를 내고, 이유 칸에 그렇게 적습니다.

## 리플레이 (S5)
지난 부품을 경보를 낼 수 있는 시각 순서대로 `/predict`에 보내고, 부품·지점마다 `d1_handoff.md` 3절의 8개 필드(부품 번호, 지점, 지점 시각, 경보 시각, 남은 시간, 남은 스테이션, 도착 여부, 경보 여부)와 판정·점수·모델 버전·정답을 남깁니다.
```bash
# 설호현 님 시험 부품 27개 + 거절 시험 1개
python -m bosch_analysis.sample_requests --data-dir <원본 CSV 폴더>
python -m tools.replay --requests-dir data/analysis/sample_requests
# 원본에서 구간을 골라 여러 부품 (기본: 1356.08부터 200개, 시연용 숫자)
python -m tools.replay --data-dir <원본 CSV 폴더> --parts 200 --pause 0.2
# 마지막 확인용: Kaggle test 파일 (정답 없음 → 요약은 판정 개수와 남은 시간만)
python -m tools.replay --data-dir <원본 CSV 폴더> --split test --start 0 --parts 1000
```
결과는 `evidence/replay/<시각>/replay.jsonl`, `summary.json`(지점별 경보 수, HOLD 수, 잡은 불량, 경보 뒤 남은 시간 중앙값). 시험: `python -m pytest tests/test_replay.py -q`
