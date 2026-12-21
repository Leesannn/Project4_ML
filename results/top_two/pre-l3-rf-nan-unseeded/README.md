# L3 진입 전 랜덤포레스트 · NaN 유지 · 시드 미지정

L3 진입 전의 L0~L2 수치 열 723개를 사용했습니다. 기존 실험과 같은 시간순 분할을 사용했고, 학습할 때 결측값을 NaN으로 유지했습니다.

| 항목 | 기존 시드 42 모델 | 이번 모델 |
| --- | --- | --- |
| 위치 | [pre-l3-rf-nan](../pre-l3-rf-nan/) | pre-l3-rf-nan-unseeded |
| 난수 설정 | `random_state=42` | `random_state=None` |
| 평가 기록 | 임계값 0.5의 Validation과 Test | 학습 시간과 모델 파일 해시 |
| 결측 처리 | NaN 유지 | NaN 유지 |

이번 학습은 168.8초가 걸렸습니다. 성능 평가와 MLflow 등록은 진행하지 않았습니다. 시드를 지정하지 않았으므로 같은 설정으로 다시 학습할 때 결과가 달라질 수 있습니다.

- [저장 모델](models/random-forest-pre-l3-nan.joblib)
- [학습 코드](train_rf_nan.py)와 [설정](config.json)
- [입력 열 순서](schema/feature_columns.json)와 [분할 기록](split.json)
- [학습 시간과 파일 해시](training_summary.json) 및 [원본 커밋과 모델 해시](source.json)

## 다시 학습하기

[기존 NaN 모델의 실행 안내](../../../experiments/top_two/pre_l3/rf_nan/README.md)에 따라 전처리 배열을 준비하고 동일한 라이브러리 버전을 설치합니다. 저장소 루트에서 아래 명령을 실행합니다. `$preparedDir`는 전처리 배열 폴더, `$numericCsv`는 원본 학습 수치 CSV 경로입니다.

```powershell
$run = '.\results\top_two\pre-l3-rf-nan-unseeded'
python "$run/train_rf_nan.py" --prepared $preparedDir --numeric $numericCsv --expected-split "$run/split.json" --output '.\data\pre_l3\rf-nan-unseeded-rerun' --jobs 4
```
