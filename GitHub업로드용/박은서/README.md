# 박은서 | Bosch 생산 라인 불량 분류 · 하이퍼파라미터 찾기

Bosch train 데이터(정답 `Response`: 1=불량, 0=정상)로 scikit-learn 모델 5종을 튜닝해서, 우리 데이터에 맞는 하이퍼파라미터를 찾았습니다. 교차검증 MCC가 가장 높은 **랜덤포레스트** 설정을 공유값으로 추천합니다.

## 결과

| 항목 | 값 |
| --- | --- |
| 선택 모델 | `RandomForestClassifier` |
| 하이퍼파라미터 | `n_estimators=300`, `max_depth=None`, `min_samples_leaf=1`, `max_features="sqrt"`, `class_weight=None`, `random_state=42` |
| 불량 판정 기준선 | `0.37` |
| 교차검증 MCC (공부용 80% 안) | `0.210` |
| 최종 평가 MCC (시험용 20%) | `0.224` |
| 최종 평가 재현율 / 정밀도 | `22.0%` / `23.7%` |

train을 무작위(seed 42)로 공부용 80%, 시험용 20%로 나눴습니다. 불량 6,879건은 전부 쓰고 정상은 10%만 남겨 124,297행으로 줄였고, 점수는 정상 1건을 10건으로 환산해 실제 비율(불량 0.58%)로 계산했습니다. 하이퍼파라미터와 기준선은 공부용 안에서만 정했고, 시험용은 마지막 채점에만 썼습니다.

## 모델별로 찾은 하이퍼파라미터

교차검증 MCC 순서입니다. 전체 값은 [`reports/하이퍼파라미터_공유.json`](reports/하이퍼파라미터_공유.json)에 있습니다.

| 순위 | 모델 | 찾은 하이퍼파라미터 | 기준선 | 교차검증 MCC | 최종 MCC |
| --- | --- | --- | --- | --- | --- |
| 1 | 랜덤포레스트 | n_estimators=300, max_depth=None, min_samples_leaf=1, max_features=sqrt, class_weight=None | 0.370 | 0.210 | 0.224 |
| 2 | HistGradientBoosting | learning_rate=0.02, max_iter=300, max_leaf_nodes=63, min_samples_leaf=20, l2_regularization=5.0, class_weight=None | 0.465 | 0.199 | 0.217 |
| 3 | 엑스트라트리 | n_estimators=300, max_depth=None, min_samples_leaf=1, max_features=sqrt, class_weight=None | 0.273 | 0.183 | 0.185 |
| 4 | 결정나무 | max_depth=10, min_samples_leaf=5, criterion=gini, class_weight=balanced | 0.975 | 0.183 | 0.156 |
| 5 | 로지스틱회귀 | C=0.005, class_weight=None (StandardScaler 후) | 0.488 | 0.133 | 0.161 |

튜닝은 `RandomizedSearchCV`(모델별 12~25개 조합, 3겹 교차검증, MCC 기준)로 했습니다.

![모델별 점수](reports/그림1_모델별_점수.png)

![혼동행렬](reports/그림2_혼동행렬.png)

![중요한 열](reports/그림3_중요한_열.png)

## 파일

| 파일 | 하는 일 |
| --- | --- |
| `step1_데이터줄이기.py` | 원본 train에서 불량 전부 + 정상 10%를 뽑아 `small_part_*.csv.gz` 만들기 |
| `하이퍼파라미터_튜닝.ipynb` | 5개 모델 튜닝, 시험용으로 최종 확인, 공유용 설정값 저장 (약 1시간) |
| `결과_시각화.ipynb` | 공유 설정값으로 1등 모델 다시 학습, 그림 3개 만들기 |
| `reports/` | 공유용 설정값(json, csv), 그림, 중요한 열 상위 15개 |

## 실행

[Kaggle Bosch 데이터](https://www.kaggle.com/competitions/bosch-production-line-performance/data)를 받아 압축을 풉니다. 이 폴더를 작업 디렉터리로 사용합니다.

```powershell
python -m pip install -r requirements.txt
python step1_데이터줄이기.py "<Bosch 데이터 폴더>"
```

그다음 `하이퍼파라미터_튜닝.ipynb` → `결과_시각화.ipynb` 순서로 셀을 실행합니다. 노트북은 결과 파일을 같은 폴더에 저장합니다. 데이터는 용량 때문에 올리지 않았습니다.
