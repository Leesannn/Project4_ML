# Bosch 생산라인 불량 판별

Bosch 생산라인의 수치형·날짜형·범주형 데이터를 `Id`로 연결하고, scikit-learn 모델 8개를 같은 생산 시각 분할에서 비교했습니다. 전체 학습 데이터 1,183,747건 중 불량은 6,879건(0.58%)입니다. [Kaggle 데이터](https://www.kaggle.com/c/bosch-production-line-performance/data)

**검증 MCC 기준으로는 `HistGradientBoostingClassifier`(HistGB)가 0.2278로 1위**였습니다. 먼저 정한 임계값을 최종 평가 구간에 적용했을 때 실제 불량 964개 중 51개를 탐지했고 정상 167개를 불량으로 표시했습니다. 모델 비교 결과는 [시각화](#모델-설정과-성능), [전체 지표 CSV](bosch_modeling/docs/model-scores.csv), [하이퍼파라미터 JSON](bosch_modeling/docs/model-parameters.json)에서 확인할 수 있습니다.

## 모델 설정과 성능

![모델 8개의 실제 하이퍼파라미터, 검증 MCC, 최종 MCC 및 AP](bosch_modeling/docs/model-parameters-and-scores.png)

### 재현 설정과 불량 판정 임계값

| 모델 | `random_state` | `n_jobs` | 불량 판정 임계값 |
|---|---:|---:|---:|
| **HistGB** | `42` | — | `0.21807206` |
| HistGB (가중치) | `42` | — | `0.95353083` |
| Decision Tree | `42` | — | `0.96669291` |
| Random Forest | `42` | `8` | `0.88223953` |
| Extra Trees | `42` | `8` | `0.90182905` |
| Logistic Regression | `42` | `None` | `0.84830248` |
| Linear SGD | `42` | `None` | `0.89660181` |
| Dummy | `None` | — | `0.50000000` |

`n_jobs`의 `—`는 해당 모델의 설정 항목에 없다는 뜻이고, `None`은 저장된 기본값입니다. 학습·평가 코드에서는 이와 별도로 `threadpool_limits(limits=8)`을 적용했습니다. 로지스틱 회귀는 최종 설정에서 56회 만에 수렴했습니다. 기존 Linear SGD는 40회 반복 한도에서 수렴 경고가 있었으며 아래 점수는 당시 저장된 모델에서 계산했습니다.

예측 점수가 임계값 **이상**이면 불량(`Response=1`)으로 판정합니다. 각 임계값은 검증 MCC가 최대가 되도록 골랐고, Dummy는 `0.5`로 고정했습니다. 최종 평가에는 검증 임계값을 그대로 적용했습니다. 표는 소수점 8자리로 반올림했으며 원래 값과 전체 모델 설정은 [설정 JSON](bosch_modeling/docs/model-parameters.json)에 있습니다.

### HistGB의 임계값을 `0.21807206`으로 정한 이유

`0.5`는 예측 점수를 분류로 바꾸는 일반적인 기준입니다. 이번 실험에서는 **검증 MCC를 가장 높이는 점수**를 판정 임계값으로 사용했습니다. 실제 불량이 712개인 검증 데이터 234,178건에서, HistGB가 낸 서로 다른 예측 점수를 임계값 후보로 모두 평가했습니다. 검증 MCC는 `0.21807205621930784`에서 **0.2278**로 가장 높았습니다. `0.5`에서의 MCC는 **0.0923**이었습니다.

![검증 데이터에서 HistGB 판정 임계값별 MCC, F1, 정밀도, 재현율 곡선](bosch_modeling/docs/histgb-threshold.png)

| 임계값 | MCC | F1 | 정밀도 | 재현율 | 불량 탐지 | 정상 오탐 |
|---|---:|---:|---:|---:|---:|---:|
| `0.01` | 0.0752 | 0.0577 | 3.37% | 19.80% | 141 | 4,037 |
| `0.05` | 0.1963 | 0.1982 | 21.11% | 18.68% | 133 | 497 |
| `0.10` | 0.2210 | 0.2154 | 28.98% | 17.13% | 122 | 299 |
| `0.11666853` (F1 최대) | 0.2270 | **0.2190** | 30.79% | 16.99% | 121 | 272 |
| **`0.21807206` (선택)** | **0.2278** | 0.2126 | 34.06% | 15.45% | 110 | 213 |
| `0.30` | 0.2156 | 0.1898 | 36.84% | 12.78% | 91 | 156 |
| `0.50` | 0.0923 | 0.0448 | 36.17% | 2.39% | 17 | 30 |

`0.5`에서 선택 임계값으로 낮추면 실제 불량을 **93개 더 탐지**하고, 정상 제품도 **183개 더 오탐**합니다. 재현율은 2.39%에서 15.45%로 올라가고 정밀도는 36.17%에서 34.06%로 내려갔습니다. F1을 최우선으로 삼았다면 `0.11666853`이 더 좋았지만, 이번 실험의 선택 기준은 MCC였습니다. 이 분석에는 저장된 **검증 점수와 정답만** 사용했습니다. [임계값별 집계 CSV](bosch_modeling/docs/histgb-threshold-sweep.csv)

### 검증 및 최종 평가 점수

**검증 구간** 234,178개 중 불량 712개

| 모델 | MCC | AP | ROC-AUC | 정밀도 | 재현율 | F1 | 정확도 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HistGB** | **0.2278** | 0.0768 | 0.5815 | 34.06% | 15.45% | 0.2126 | 99.65% |
| HistGB (가중치) | 0.2258 | 0.0760 | 0.5916 | 34.07% | 15.17% | 0.2099 | 99.65% |
| Decision Tree | 0.2129 | 0.0678 | 0.6041 | 28.54% | 16.15% | 0.2063 | 99.62% |
| Random Forest | 0.2012 | 0.0625 | 0.6018 | 25.56% | 16.15% | 0.1979 | 99.60% |
| Extra Trees | 0.1736 | 0.0542 | 0.5793 | 25.44% | 12.08% | 0.1638 | 99.63% |
| Logistic Regression | 0.1459 | 0.0361 | 0.5797 | 12.64% | 17.56% | 0.1470 | 99.38% |
| Linear SGD | 0.1102 | 0.0163 | 0.6004 | 7.79% | 16.71% | 0.1062 | 99.15% |
| Dummy | 0.0000 | 0.0030 | 0.5000 | 0.00% | 0.00% | 0.0000 | 99.70% |

**최종 평가 구간** 236,634개 중 불량 964개

| 모델 | MCC | AP | ROC-AUC | 정밀도 | 재현율 | F1 | 정확도 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HistGB** | 0.1096 | 0.0262 | 0.5846 | 23.39% | 5.29% | 0.0863 | 99.54% |
| HistGB (가중치) | **0.1131** | 0.0267 | 0.5718 | 24.41% | 5.39% | 0.0884 | 99.55% |
| Decision Tree | 0.1118 | 0.0211 | 0.5613 | 22.22% | 5.81% | 0.0921 | 99.53% |
| Random Forest | 0.0924 | 0.0250 | 0.5710 | 13.01% | 6.95% | 0.0906 | 99.43% |
| Extra Trees | 0.0664 | 0.0213 | 0.5147 | 13.23% | 3.53% | 0.0557 | 99.51% |
| Logistic Regression | 0.0937 | 0.0163 | 0.5885 | 8.56% | **11.20%** | 0.0970 | 99.15% |
| Linear SGD | 0.0626 | 0.0095 | 0.5759 | 4.55% | 10.27% | 0.0630 | 98.76% |
| Dummy | 0.0000 | 0.0041 | 0.5000 | 0.00% | 0.00% | 0.0000 | 99.59% |

**MCC**는 정상·불량 예측의 혼동행렬을 모두 반영합니다. **정밀도**는 불량으로 표시한 제품 중 실제 불량 비율, **재현율**은 실제 불량 중 탐지한 비율, **F1**은 정밀도와 재현율의 조화평균입니다. **AP**는 정밀도–재현율 곡선을, **ROC-AUC**는 재현율과 정상 오탐률의 관계를 요약합니다. 두 지표는 모델별 단일 임계값과 무관합니다. 최종 평가에서 Logistic Regression은 불량 108개를 탐지했고 정상 1,154개를 불량으로 표시했습니다. [전체 지표 CSV](bosch_modeling/docs/model-scores.csv)에 각 모델의 `TN`, `FP`, `FN`, `TP`도 있습니다.

[검증·최종 점수와 임계값을 한눈에 보는 이미지](bosch_modeling/docs/evaluation-metrics.png)

![검증 및 최종 평가 MCC, 최종 재현율과 정밀도–재현율 곡선](bosch_modeling/docs/model-comparison.png)

## 데이터와 검증 방식

| 파일 | 역할 |
|---|---|
| `train_numeric.csv` | 수치형 측정값과 정답 `Response` (`0` 정상, `1` 불량) |
| `train_date.csv` | 공정별 생산 시각 |
| `train_categorical.csv` | 범주형 공정 기록 |

1. 세 파일의 `Id` 일치 여부를 확인했습니다. `Id`는 연결에만 사용했고 `Response`는 정답으로 분리했습니다.
2. 제품의 최초 생산 시각의 60%, 80% 분위수(`method='higher'`)를 경계로 시간순 분할했습니다. 두 경계는 원본 시각 단위로 약 `991.42`, `1356.56`입니다. 시각을 확인할 수 없거나 앞 구간에서 시작해 경계까지 생산 기록이 이어진 행은 제외했습니다. `train_test_split`을 사용하지 않아 `test_size`, `stratify`, 분할 시드는 적용하지 않았습니다.
3. 학습 구간에서 수치 변수 160개를 골랐습니다. 날짜는 공정별 최초·최종 시각과 기록 수 등으로 요약했습니다. 범주형은 공정별 기록 수와 공정당 최대 3개의 대표 열을 사용했으며, 범주 인코더는 `max_categories=64`로 설정했습니다. 상수 제거 후 공통 변수는 438개입니다. HistGB 두 모델은 연속형 변수의 비결측 관측 중 최빈값과 다른 값이 최소 200건인 변수들을 남겨 총 340개를 사용했습니다.

| 구간 | 제품 수 | 전체 train 대비 | 불량 건수 | 구간 불량률 |
|---|---:|---:|---:|---:|
| 학습 | 690,157 | 58.30% | 5,091 | 0.74% |
| 검증 | 234,178 | 19.78% | 712 | 0.30% |
| 최종 평가 | 236,634 | 19.99% | 964 | 0.41% |
| 제외 | 22,778 | 1.92% | 112 | — |

최종 평가 구간은 원래 실험에서 사용한 생산 기간과 같습니다. 이 결과는 단일 시간 분할에서 완성품 기록을 사용한 평가입니다. 생산 도중의 탐지 성능은 별도 검증이 필요합니다. Kaggle test 파일은 이번 학습·비교에 사용하지 않았습니다.

## 재현 방법

[Kaggle 데이터 페이지](https://www.kaggle.com/c/bosch-production-line-performance/data)에서 train CSV 세 개를 받아 압축을 풉니다. 아래의 `path/to/bosch-data`를 CSV가 들어 있는 폴더 경로로 바꿔 저장소 루트에서 실행합니다. 실험 환경은 Python 3.13과 scikit-learn 1.9.1입니다. CSV가 수 GB이므로 전처리 결과를 저장할 디스크 공간도 필요합니다.

```bash
python -m pip install -r bosch_modeling/requirements.txt
python bosch_modeling/train_validate.py --data-dir "path/to/bosch-data"
python bosch_modeling/compare_classic_models.py
python bosch_modeling/render_classic_comparison.py
python bosch_modeling/export_readme_assets.py
python bosch_modeling/plot_histgb_threshold.py
```

첫 스크립트는 세 CSV를 전처리하고 기존 모델 5개를 학습합니다. 이후 스크립트는 저장한 train 특징과 분할을 재사용해 Decision Tree, Logistic Regression, Random Forest를 추가합니다. 학습 결과와 캐시는 `bosch_modeling/results/` 및 `bosch_modeling/extended_results/`에, 공개용 그림과 집계 지표는 `bosch_modeling/docs/`에 저장됩니다. 한글 그림을 다시 만들 때는 Malgun Gothic(맑은 고딕)이 설치된 환경을 사용하세요.

| 경로 | 역할 |
|---|---|
| [`train_validate.py`](bosch_modeling/train_validate.py) | 세 train CSV 전처리와 초기 모델 학습 |
| [`compare_classic_models.py`](bosch_modeling/compare_classic_models.py) | 추가 모델 학습과 8개 모델 비교 |
| [`render_classic_comparison.py`](bosch_modeling/render_classic_comparison.py) | 저장 점수에서 지표를 재계산하고 비교 시각화 생성 |
| [`export_readme_assets.py`](bosch_modeling/export_readme_assets.py) | README용 그림, 모델 설정, 점수 내보내기 |
| [`plot_histgb_threshold.py`](bosch_modeling/plot_histgb_threshold.py) | HistGB 검증 점수의 임계값별 지표 계산과 곡선 생성 |
