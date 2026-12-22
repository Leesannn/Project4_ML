# 박은서 - 모델 5개 비교 (하이퍼파라미터 탐색)

Bosch train 데이터만 써서 모델 5개(HistGradientBoosting, 랜덤포레스트, 엑스트라 트리, 의사결정나무, 로지스틱회귀)를 같은 조건으로 학습하고, 모델마다 가장 잘 나온 하이퍼파라미터를 정리했습니다. Kaggle test 파일은 쓰지 않았습니다.

## 데이터 나누기 (`code/01_split.py`)
- `train_numeric.csv` + `train_date.csv`를 Id로 연결, 부품마다 가장 늦은 시각 기준으로 **시간순 정렬 후 60 : 20 : 20** (학습 / 검증 / 마지막 확인용)
- 사용 1,183,165행, 열 968개, 결측 약 81% (시각 정보 없는 582행 제외)
- 학습 709,899행(불량 5,187) / 검증 236,633행(불량 722) / 확인용(Test) 236,633행(불량 968, 순위를 정한 뒤 1·2위 모델만 한 번 평가)

## 학습 방법 (`code/02_train.py`)
- 학습 구간으로 학습, 검증 구간으로 평가. 불량 확률 0.5 이상이면 불량으로 판정
- 점수: F1(정밀도와 재현율의 균형), 같으면 재현율(실제 불량 중 잡아낸 비율)
- 불량이 0.7%뿐이라 `class_weight`(불량 1개를 정상 몇 개만큼 중요하게 볼지)를 함께 탐색
- 이번 결과는 1단계 "넓은 탐색"(모델당 5~6개 후보)까지입니다. 2단계 "주변 탐색"은 아직 안 돌렸습니다.
- random_state(무작위 시드)는 고정하지 않았습니다. 다시 돌리면 숫자가 조금 달라질 수 있습니다.
- 의사결정나무는 `02_train_fast_dt.py`(열을 일부만 보는 빠른 버전)로 돌렸습니다.

## 결과 (검증 구간, 불량 722개 기준)

| 순위 | 모델 | F1 | 재현율 | 정밀도 | 잡은 불량 | 잘못 울린 정상 | 가장 좋았던 하이퍼파라미터 |
|---|---|---|---|---|---|---|---|
| 1 | HistGradientBoosting | 0.170 | 0.211 | 0.143 | 152 | 914 | learning_rate=0.1, max_iter=100, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0, class_weight=20 |
| 2 | 랜덤포레스트 | 0.168 | 0.201 | 0.144 | 145 | 864 | n_estimators=100, max_depth=16, min_samples_leaf=10, max_features=sqrt, class_weight=80 |
| 3 | 엑스트라 트리 | 0.160 | 0.198 | 0.135 | 143 | 920 | n_estimators=100, max_depth=12, min_samples_leaf=20, max_features=0.06, class_weight=40 |
| 4 | 의사결정나무 | 0.126 | 0.188 | 0.094 | 136 | 1,306 | max_depth=7, min_samples_leaf=50, class_weight=40, criterion=entropy |
| 5 | 로지스틱회귀 | 0.042 | 0.026 | 0.109 | 19 | 155 | C=1.0, class_weight=없음 |

- 나무 계열은 `class_weight`를 주면 재현율이 0.03 → 0.20 근처로 크게 올라갔습니다.
- 1, 2위(HistGradientBoosting, 랜덤포레스트)는 차이가 작아 다음 단계에서 둘 다 더 다듬어 볼 만합니다.

## Test 결과 (마지막 확인용 구간, 불량 968개 기준)

12/16에 학습해 저장한 1·2위 모델을 다시 학습하지 않고 12/22에 한 번 평가했습니다. 평가 전에 검증 결과가 위 표와 같은지 확인했습니다.

| 모델 | F1 | 재현율 | 정밀도 | 잡은 불량 | 잘못 울린 정상 |
|---|---|---|---|---|---|
| HistGradientBoosting | 0.0979 | 0.108 | 0.089 | 105 | 1,071 |
| 랜덤포레스트 | 0.0965 | 0.105 | 0.089 | 102 | 1,044 |

보고서: [PDF](../../../../reports/박은서/제조데이터_F1_모델비교_박은서.pdf)

## 파일
- `code/01_split.py` 데이터 나누기 (원본 CSV는 용량이 커서 올리지 않음, 실행 시 상위 폴더의 `bosch-production-line-performance/`를 읽음)
- `code/02_train.py` 모델별 탐색 (`python 02_train.py <캐시폴더> <HGB|RF|ET|DT|LR> <후보 수>`)
- `code/02_train_fast_dt.py`, `code/02_train_limited.py` 의사결정나무용 변형
- `code/03_test_eval.py` 저장한 1·2위 모델의 Test 평가 (`python 03_test_eval.py <캐시폴더>`, `split_info.json`과 `results_*.jsonl`을 코드 옆에 두고 실행)
- 결과 파일은 [`results/screening/박은서/`](../../../../results/screening/박은서/)에 있습니다: `results_*.jsonl` 후보별 전체 기록, `모델별_최고결과.csv` 위 표, `split_info.json` 나누기 정보, `test_result.json` Test 결과, `test_rerun.json` 김형준이 같은 설정으로 다시 학습해 본 참고 기록
