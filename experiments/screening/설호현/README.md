# 설호현 · 제조데이터 F1 모델 비교 (2026-12-16)

`train_numeric.csv`와 `train_date.csv`를 `Id`로 연결해 다섯 모델을 학습했습니다. 제품별 마지막 유효 시각과 `Id` 순서로 정렬해 Train·Validation·Test를 60:20:20으로 나눴습니다. 판정 임계값은 0.5이며, Validation의 불량 F1과 재현율로 순위를 정했습니다.

| Validation 순위 | 모델 | Validation F1 | Test F1 |
|---:|---|---:|---:|
| 1 | 랜덤포레스트 | 0.159021 | 0.091800 |
| 2 | 히스토그램 그래디언트 부스팅 | 0.125813 | 0.076447 |
| 3 | 결정나무 | 0.110445 | — |
| 4 | 엑스트라 트리 | 0.016327 | — |
| 5 | 로지스틱 회귀 | 0.011024 | — |

36개 조합 중 35개 학습을 완료했고, 결정나무 후보 하나는 실행 시간 예산에 따라 434초에 종료했습니다. 상위 두 모델의 Test 혼동행렬과 실제 하이퍼파라미터는 결과에 있습니다. [원본 결과 JSON](../../../results/screening/설호현/results.json) · [학습 로그](../../../results/screening/설호현/training.log) · [최종 PDF](../../../reports/설호현/제조데이터_재현율_모델비교(설호현).pdf)

## 실행 방법

Windows의 Python 3.13과 맑은 고딕 글꼴을 사용했습니다. 저장소 루트에서 원본 CSV 경로와 새 작업 폴더를 지정합니다. 원본 실행에서 전처리 행렬은 약 4.6GB였습니다.

```powershell
$code = 'experiments/screening/설호현'
$run = 'tmp/hohyeon_f1_rerun'
python -m pip install -r "$code/requirements.txt"
python "$code/prepare_data.py" --numeric 'C:/data/train_numeric.csv' --dates 'C:/data/train_date.csv' --work-dir $run
python -u "$code/train_f1.py" --work-dir $run
python "$code/build_report.py" --results "$run/results.json" --output "$run/report.pdf"
```

재실행 코드는 당시 중단 후 사용한 후보 설정부터 시작합니다. 난수 시드는 지정하지 않으므로 점수와 순위는 달라질 수 있습니다. 저장된 결과로 PDF를 다시 만들 때는 `--results 'results/screening/설호현/results.json' --report-date 2026-12-16`과 새 `--output` 경로를 지정합니다.
