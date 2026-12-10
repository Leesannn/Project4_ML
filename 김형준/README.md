# 김형준 · 검증 코드와 하이퍼파라미터

Bosch 불량 예측에서 sklearn 모델 6종을 시간 순으로 검증한 코드와, 팀 공유용 하이퍼파라미터입니다.

## 결과 요약 (시간 순 AUC, 시험지 236,616개 · 불량 964개)

| 모델 | AUC | 재검사 5% 안에서 잡은 불량 |
| --- | --- | --- |
| 히스토그램 부스팅 | 0.573 | 160 |
| 랜덤 포레스트 | 0.570 | 152 |
| 엑스트라 트리 | 0.567 | 159 |
| 결정 나무 | 0.553 | 152 |
| 로지스틱 회귀 | 0.530 | 147 |
| 게으른 모델 (기준) | 0.500 | 57 |

설정값과 쉬운 설명은 `reports/hyperparams.pdf`에 있습니다. 이 값들은 튜닝으로 찾은 최적값이 아니라 처음 정한 시작값입니다.

## 파일

| 파일 | 하는 일 |
| --- | --- |
| `scripts/recipe.py` | 데이터 읽기 · 시간 순 나누기 · 특징 817칸 만들기 (다른 파일이 불러 씀) |
| `scripts/12_sklearn_validation.py` | 검증 기초: 시험지/정답지 나누기, 결정 나무, 랜덤 포레스트, 기준 바꾸기, 섞기 vs 시간 순, 교차 검증 |
| `scripts/13_more_models.py` | 모델 6종 비교 (시간 순 / 무작위 분할) |
| `scripts/14_defect_reasons.py` | 불량 부품에 자주 나타나는 특징 |
| `scripts/15_export_hyperparams.py` | 하이퍼파라미터를 `reports/hyperparams.json` · `.csv`로 내보내기 |
| `scripts/16_hyperparams_pdf.py` | `reports/hyperparams.pdf` 만들기 (Google Chrome 필요) |

## 실행

데이터(Kaggle Bosch train/test를 parquet으로 바꾼 `data/parquet/`, `data/interim/station_time.parquet`)가 프로젝트 폴더에 있어야 합니다. 데이터는 용량 때문에 올리지 않았습니다.

```bash
python scripts/13_more_models.py        # 약 10분, 메모리 10GB 이상
python scripts/15_export_hyperparams.py
python scripts/16_hyperparams_pdf.py
```

필요한 패키지: scikit-learn, lightgbm, pandas, polars, numpy, mlflow

## 비교 규칙

- 나누는 방식(시작 시각 기준 앞 80% 공부 / 뒤 20% 시험)과 특징 817칸은 그대로 두고 설정값만 바꿉니다.
- 점수는 시간 순 AUC와 상위 5% 잡은 불량으로 비교합니다. 무작위로 섞어 나눈 점수는 부풀려져서 비교에 쓰지 않습니다.
