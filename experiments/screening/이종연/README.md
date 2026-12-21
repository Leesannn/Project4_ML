# Bosch 제조 불량 분류 모델 비교

프롬프트로 정의한 실험에서 다섯 분류 모델을 각각 5개 설정으로 학습했다. 시간순 Validation의 불량 F1로 모델별 설정과 전체 순위를 고정한 뒤, 1·2위 모델을 Test에서 평가했다. 이 폴더의 범위는 2026-12-16에 실행한 5개 모델 비교 실험이다.

[결과 PDF](../../../reports/이종연/제조데이터_재현율_모델비교.pdf) · [전체 후보와 지표](../../../results/screening/이종연/final.json) · [실험 프롬프트](PROMPT.md)

## 측정 결과

| Validation 순위 | 모델 | Validation 불량 F1 | Test 불량 F1 | Test 불량 재현율 |
|---:|---|---:|---:|---:|
| 1 | 랜덤포레스트 | 0.167448 | 0.086178 | 7.9545% |
| 2 | 히스토그램 그래디언트 부스팅 | 0.162830 | 0.099297 | 10.9504% |
| 3 | 엑스트라 트리 | 0.160332 | — | — |
| 4 | 로지스틱 회귀 | 0.149028 | — | — |
| 5 | 결정나무 | 0.109813 | — | — |

모델별 후보 5개를 학습·평가했다. 로지스틱 회귀 후보 5개는 180회 반복 한도에 도달했고, 반환된 모델로 Validation을 평가했다. 난수 시드를 지정하지 않아 재실행 시 조합과 점수가 달라질 수 있다. [결과 폴더](../../../results/screening/이종연/)에는 당시의 측정값이 들어 있다.

## 데이터와 평가

- [Bosch 원본 데이터](https://www.kaggle.com/c/bosch-production-line-performance/data)에서 `train_numeric.csv`와 `train_date.csv`가 필요하다. 두 파일을 `Id`로 연결하고 `Response=1`을 불량으로 정의했다. 학습 입력은 `train_numeric.csv`의 수치 특성 968개다.
- 제품별로 관측된 가장 늦은 시각을 구했다. 시각이 없는 582행(불량 2건)을 제외하고 시각, `Id` 차례로 오름차순 정렬했다. Train은 709,899행, Validation은 236,633행, Test는 236,633행이다.
- 결정나무·랜덤포레스트·엑스트라 트리·로지스틱 회귀는 결측값을 −2로 대체한 뒤 2를 더해 희소 행렬로 표현했다. 로지스틱 회귀에는 Train에서 계산한 표준편차로 추가 스케일링을 적용했다. 히스토그램 그래디언트 부스팅은 모델의 내장 결측 처리를 사용했다.
- 모델별 초기 조합 3개를 비교한 뒤, 당시 Validation 최적 조합 주변에서 새 후보 2개를 평가했다. `P(Response=1) ≥ 0.5`를 불량으로 판정했다. 반올림 전 F1, 재현율 순으로 비교했고, 둘 다 같으면 모델 안에서 앞서 실행한 후보를 선택했다. 모델 간 동률은 공동 순위로 기록했다.

## 다시 실행하기

측정 환경은 Python 3.13.15와 scikit-learn 1.9.1이다. 압축을 푼 두 CSV를 한 폴더에 둔다. `train_numeric.csv/train_numeric.csv`처럼 파일명과 같은 하위 폴더가 있는 압축 해제 구조도 지원한다. 전체 데이터 실험에서는 중간 배열용 디스크 여유 공간 약 15 GB를 권장한다. 메모리가 부족하면 `--sequential`로 한 모델씩 실행할 수 있다.

이 폴더에서 실행한다. `PATH_TO_BOSCH_CSV_DIR`을 두 CSV가 있는 경로로 바꾼다.

```sh
python -m venv .venv
```

PowerShell에서는 `.\.venv\Scripts\Activate.ps1`, macOS·Linux 셸에서는 `source .venv/bin/activate`로 환경을 활성화한다.

```sh
python -m pip install -r requirements.txt
python run.py --data-dir "PATH_TO_BOSCH_CSV_DIR" --work-dir .runs/run-01
```

새 실행마다 새 `--work-dir`을 사용한다. 실행하면 지정한 폴더에 분할 배열, 후보별 로그, 모델별 최적 `.joblib`, `final.json`이 만들어진다. 측정 기록은 [팀 결과 폴더](../../../results/screening/이종연/)에 보관한다. 재실행 산출물은 Git에서 제외되는 `.runs/`에 둔다.

## 결과 확인과 PDF 생성

동봉한 결과의 지표 산식, 후보 중복 여부, 순위와 Test 대상은 원본 데이터 없이 검산할 수 있다.

```sh
python -m scripts.verify results
python -m scripts.report .runs/run-01/final.json .runs/run-01/report.pdf
```

두 번째 명령은 재실행으로 얻은 결과에서 PDF를 만든다. Windows에서는 설치된 맑은 고딕을 사용한다. 다른 환경에서는 `--regular-font`와 `--bold-font`에 한글을 지원하는 TrueType `.ttf` 파일을 각각 지정한다.

| 경로 | 역할 |
|---|---|
| `run.py` | 원본 파일 읽기, 분할 검산, 후보 튜닝, 최종 Test 평가 실행 |
| `scripts/prepare.py`, `scripts/make_splits.py` | 원본 CSV 읽기, `Id` 연결, 시간순 분할과 입력 행렬 구성 |
| `scripts/search.py` | 다섯 모델 탐색, Validation 순위 고정, 1·2위 Test 평가 |
| `scripts/verify.py`, `scripts/report.py` | 지표·순위 교차 검산과 PDF 생성 |
| [`locked-validation.json`](../../../results/screening/이종연/locked-validation.json), [`splits.json`](../../../results/screening/이종연/splits.json) | Test 평가 전에 고정한 순위와 분할 기록 |
