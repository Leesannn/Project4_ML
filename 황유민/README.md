# 황유민 | Bosch 생산 라인 불량 분류

Bosch 생산 라인 데이터에서 scikit-learn 모델 설정 12개를 비교하고, 불량 클래스의 검증 F1이 가장 높은 설정과 판정 기준선을 선택했습니다. 정답은 `train_numeric.csv`의 `Response`입니다.

## 결과

| 항목 | 값 |
| --- | --- |
| 선택 모델 | `HistGradientBoostingClassifier` |
| 하이퍼파라미터 | `max_leaf_nodes=31`, `max_iter=100`, `learning_rate=0.1`, `class_weight=None` |
| 불량 판정 기준선 | `0.2546299269` |
| 검증 F1 | `0.1909` |
| 최종 평가 F1 | `0.2084` |

정답이 있는 데이터를 층화 무작위로 학습 60%, 검증 20%, 최종 평가 20%로 나눴습니다. 학습에는 정상 150,000건과 불량 4,127건을 사용했습니다. 모델과 기준선을 고른 뒤 독립 평가용 236,750건에서 최종 점수를 계산했습니다.

- [시각화 리포트](reports/report.html)에서 데이터 분포, 기준선별 F1, 혼동행렬을 확인할 수 있습니다.
- [하이퍼파라미터 비교표](reports/model_selection/hyperparameter_results.csv)에 12개 설정이 들어 있습니다.
- [최종 평가표](reports/evaluation/holdout_metrics.csv)에서 기본 기준선과 선택 기준선의 결과를 비교할 수 있습니다.

## 실행

[Kaggle Bosch 데이터](https://www.kaggle.com/competitions/bosch-production-line-performance/data)를 받아 압축을 풉니다. Python 3.13 환경에서 이 폴더를 작업 디렉터리로 사용합니다.

```powershell
python -m pip install -r requirements.txt
python scripts/bosch_failure_baseline.py --data-dir "<Bosch 데이터 폴더>" --output-dir reports
```

`--export-splits` 옵션을 사용하면 학습·검증·최종 평가별 시험지와 정답지를 로컬에 저장할 수 있습니다.
