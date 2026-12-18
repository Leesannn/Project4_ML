# Bosch 학습 DAG 로컬 실행

`bosch_model_training`은 수동으로 실행합니다. CSV 입력을 확인하고 [기존 재학습 스크립트](../results/top_two/histgb-10-rf-09-handoff/training/retrain_selected.py)를 호출한 뒤 모델과 평가 파일을 검증합니다. 검증 결과에 HistGB가 있으면 [기존 등록 스크립트](../tools/mlflow/register_candidate.py)로 MLflow 후보 버전을 등록합니다. Airflow의 DAG 폴더는 이 저장소의 `pipelines/dags`를 가리켜야 합니다.

## 학습 환경 준비

Airflow가 실행되는 Linux 환경에서 학습용 Python 3.12 가상환경을 만듭니다. 아래 명령은 저장소 루트에서 실행합니다.

```bash
python3 -m venv ~/.venvs/bosch-training
~/.venvs/bosch-training/bin/python -m pip install \
  -r results/top_two/histgb-10-rf-09-handoff/training/requirements.txt
```

다른 위치에 학습 환경을 만들었다면 Airflow를 시작하는 셸에서 `BOSCH_TRAINING_PYTHON`을 해당 가상환경의 `bin/python` 절대 경로로 설정합니다.

## MLflow 환경 준비

HistGB 후보를 등록할 때 사용하는 별도 Python 3.12 가상환경을 저장소 루트에서 준비합니다.

```bash
python3 -m venv ~/.venvs/bosch-mlflow
~/.venvs/bosch-mlflow/bin/python -m pip install -r tools/mlflow/requirements.txt
```

로컬 MLflow를 사용하는 경우 별도 터미널에서 서버를 실행합니다.

```bash
mkdir -p "$HOME/bosch-mlflow/artifacts"
~/.venvs/bosch-mlflow/bin/mlflow server --host 127.0.0.1 --port 5000 --workers 1 \
  --backend-store-uri "sqlite:///$HOME/bosch-mlflow/mlflow.db" \
  --artifacts-destination "$HOME/bosch-mlflow/artifacts"
```

기본 접속 주소는 `http://127.0.0.1:5000`입니다. 다른 서버에 연결할 때는 Airflow를 시작하는 셸에서 `MLFLOW_TRACKING_URI`를 설정합니다. 등록용 Python의 경로를 바꿀 때는 같은 셸에서 `BOSCH_MLFLOW_PYTHON`에 가상환경의 `bin/python` 절대 경로를 지정합니다.

## 수동 실행과 결과 확인

Airflow UI의 `bosch_model_training`에서 일시정지를 해제하고 **Trigger Dag**를 선택합니다.

- `numeric_csv`와 `date_csv`에는 Airflow에서 읽을 수 있는 원본 CSV의 절대 경로를 입력합니다. WSL에서는 Windows의 `C:` 드라이브를 `/mnt/c/` 아래에서 찾을 수 있습니다.
- `model`은 `histgb`(기본값), `random_forest`, `both` 중에서 선택합니다.
- 실행 결과 경로는 `retrain` 태스크 로그에서 볼 수 있습니다. `$AIRFLOW_HOME/bosch-training/`(기본 `~/airflow/bosch-training/`) 아래에 실행별 폴더와 `try-01-*`, `try-02-*` 같은 시도별 폴더가 생깁니다. 각 시도의 `training.log`는 해당 시도 폴더에 남습니다.
- 재학습이 실패하면 Airflow가 30초 뒤 한 번 더 시도합니다. `verify_artifacts` 로그에 기록된 `manifest.json`에는 검증을 끝낸 모델, 산출물 목록, 분할별 건수가 들어 있습니다.
- HistGB를 학습한 실행은 검증 완료 후 `register_mlflow_candidate`에서 후보를 등록합니다. `random_forest`만 학습한 실행은 등록 태스크를 건너뜁니다.
- 등록 태스크의 로그와 XCom에서 Airflow Run ID, MLflow Run ID, Registry 버전, 완료 기록 경로를 볼 수 있습니다. 검증한 `manifest.json`과 모델 파일의 해시가 모두 같은 버전이 있으면 등록 태스크를 다시 실행해도 기존 버전과 Tracking Run을 재사용합니다.

## 새 학습 데이터 배치 제출

새 CSV 쌍을 받으면 `bosch_training_data`와 `bosch_model_training`의 일시정지를 해제한 뒤, `bosch_training_data`를 수동 실행합니다. `numeric_csv`와 `date_csv`에 작성이 끝난 CSV의 절대 경로를 넣고 `model`을 선택합니다.

1. `prepare_training_batch`가 두 CSV의 헤더, 부품 `Id`의 중복과 일치 여부, 각 부품의 `Response` 값(`0` 또는 `1`)을 검사합니다. 준비가 끝난 CSV 사본과 건수·SHA-256은 `$AIRFLOW_HOME/bosch-training-batches/<batch_id>/`에 보관합니다. `AIRFLOW_HOME`의 기본 경로는 `~/airflow`입니다.
2. `trigger_training`은 검증된 CSV 사본을 `bosch_model_training`에 전달하고 `batch__<batch_id>` Run을 생성합니다. 배치 ID는 두 CSV의 내용으로 계산합니다. 같은 내용의 파일을 다시 제출하면 `trigger_training`이 `skipped`로 끝나고 기존 학습 Run을 볼 수 있습니다. 학습이 실패했을 때는 Airflow에서 해당 학습 Run의 실패 태스크를 다시 실행합니다.
3. 학습 Run의 `manifest.json`에서 `data_batch`를 확인하면 어떤 배치와 `batch_manifest.json`을 사용했는지 추적할 수 있습니다. 입력 오류는 준비 DAG의 로그에 남습니다.

## 학습 파이프라인 상태 점검

`bosch_pipeline_health`는 `bosch_training_data`와 `bosch_model_training`의 최근 실패, 오래 대기하거나 실행 중인 Run, 마지막 성공 Run을 조회합니다. 먼저 Airflow Connection `bosch_health_api`를 만듭니다. 로컬 Simple Auth 환경에서는 연결 유형을 HTTP로 지정하고, Host `127.0.0.1`, Schema `http`, Port `8080`, 그리고 두 DAG를 조회할 수 있는 계정의 Login과 Password를 입력합니다.

`bosch_pipeline_health`를 수동 실행하면 최근 24시간의 실패와 15분 이상 정체된 Run을 확인합니다. 실행 화면에서 `lookback_hours`와 `stale_minutes`를 바꿀 수 있습니다. 태스크 로그와 XCom에 DAG·Run ID, 실패 태스크와 시도 번호, 확보된 배치 ID가 표시됩니다. 새 점검 기록은 `$AIRFLOW_HOME/bosch-pipeline-health/findings/`에 한 번만 저장되므로 같은 실패를 다시 확인해도 기존 파일을 유지합니다.
