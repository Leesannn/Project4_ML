# Bosch L3 진입 드리프트 검사

모델 학습 구간에서 뽑은 기준 부품 2,000건과 검사 대상 부품의 L3 진입 전 측정값을 비교합니다. `--replay-root`는 가장 최근에 저장이 완료된 리플레이 폴더에서 중복을 뺀 L3 진입 부품 전체를 한 번에 검사합니다. `--feed`로 데이터를 계속 추가하는 파일을 읽는 경우에는 1,000건씩 검사합니다.

## 로컬 실행

저장소 루트의 PowerShell에서 실행합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r .\monitoring\drift\requirements.txt
```

운영 모델의 학습 기간을 확인해 `$trainStart`와 `$trainEnd`에 원본 CSV의 시간 단위로 입력합니다. 처음 관측 시각이 시작 경계 이상이고 마지막 관측 시각이 종료 경계 미만인 부품 중, L3에 도달한 부품을 고정 시드로 뽑습니다. L3 첫 시각보다 모든 날짜가 앞선 스테이션의 측정값만 사용하고 결측값은 그대로 둡니다.

```powershell
$csvRoot = 'C:\Users\Playdata\Desktop\4차 프로젝트'
$trainStart = Read-Host '학습 구간 시작 시각'
$trainEnd = Read-Host '학습 구간 종료 시각'
.\.venv\Scripts\python .\monitoring\drift\prepare_reference.py `
  --dates "$csvRoot\train_date.csv\train_date.csv" `
  --numeric "$csvRoot\train_numeric.csv\train_numeric.csv" `
  --start $trainStart --end $trainEnd `
  --output .\data\drift\reference\l3_entry.parquet
```

리플레이가 보낸 요청을 JSON Lines 형식으로 `data/feed/requests.jsonl`에 둡니다. 한 줄은 `part_id`, `checkpoint`, `cutoff`, `records`를 가진 요청 한 건입니다. `records`에는 원본 숫자와 `null`이 들어갑니다. `replay.jsonl`의 판정 로그와 별도로 이 피드 입력을 준비합니다.

```json
{"part_id":1234,"checkpoint":"l3_entry","cutoff":1360.52,"records":{"L0_S0_D1":1300.1,"L0_S0_F0":0.03,"L0_S0_F2":null}}
```

```powershell
.\.venv\Scripts\python .\monitoring\drift\check_drift.py `
  --feed .\data\feed\requests.jsonl `
  --reference .\data\drift\reference\l3_entry.parquet `
  --output .\data\drift
```

피드는 한 줄이 완성될 때 줄바꿈을 붙이고 기존 줄 뒤로 추가합니다. 같은 지점의 같은 부품 ID는 처음 한 번만 셉니다. 피드를 교체하거나 기준 파일·묶음 크기를 바꾸면 새 결과 폴더를 사용합니다. 기준 구간과 리플레이 구간은 서로 다른 부품으로 준비합니다.

## 판정과 결과 파일

`config.yaml`에 시연용 시작값을 모아 뒀습니다.

- 학습 기준과 검사 대상 양쪽에 실제 측정값이 각각 100개 이상 있는 열에서 PSI를 계산합니다. PSI가 0.10 이상인 열의 비율이 30%를 초과하면 `drift_detected`를 기록합니다.
- 스테이션별 결측률은 해당 스테이션 측정 열의 비어 있는 칸 비율입니다. 기준보다 5%p 이상 오른 스테이션이 있으면 `missing_alert`를 기록합니다.
- `--feed` 모드에서 신규 부품이 1,000건에 못 미치면 `waiting`을 출력하고 최신 파일을 유지합니다. 완료 폴더의 L3 진입 부품이 0건이면 `no_l3_entries`를 출력합니다. 부품은 있지만 비교할 열이 없으면 요약의 `status`는 `insufficient_measurements`이고 `drift_share`는 `null`입니다. 이 경우에도 결측률은 계산합니다.

```text
data/drift/
├── reference/l3_entry.parquet
├── windows/l3_entry-000001/
│   ├── report.html
│   └── summary.json
└── latest_summary.json
```

Airflow는 `latest_summary.json`의 `window_id`, `status`, `drift_detected`, `missing_alert`를 확인합니다. 파일은 HTML과 구간 요약이 완료된 뒤 갱신됩니다. 한 번에 검사 Job을 하나 실행하고, 완료 직후 최신 요약을 읽어 아직 처리하지 않은 `window_id`에 대해서만 조치합니다. 결과가 기다리는 상태라면 이전 요약의 `window_id`가 유지됩니다.

같은 Kubernetes Job의 재시도에는 같은 실행 ID가 전달됩니다. 이미 요약을 저장한 실행 ID로 재시도하면 이전 결과를 반환합니다.

## 쿠버네티스 Job

`monitoring`의 리플레이 Job은 FastAPI에 요청을 보내고 `evidently-feed` PVC의 `/shared/feed/replay/<실행시각>/`에 `replay.jsonl`과 `summary.json`을 저장합니다. Evidently Job은 같은 PVC를 읽기 전용으로 연결하고, 두 파일이 모두 있는 가장 최근 실행을 고릅니다. 저장이 완료된 실행이 없으면 `waiting_for_replay`를 출력합니다.

Docker Desktop에서 저장소 루트 기준으로 이미지와 PVC를 준비합니다.

```powershell
docker build -f .\tools\replay.Dockerfile -t bosch-replay:local .
docker build -t bosch-evidently-drift:local .\monitoring\drift
kubectl --context docker-desktop apply -f .\deploy\k8s\evidently-volumes.yaml
```

리플레이 Job을 시작하기 전에 `evidently-feed` PVC의 `/shared/feed/input`에 `expected.json`과 그 파일이 참조하는 `<case>__<checkpoint>.json` 요청을 준비합니다. `evidently-drift` PVC에는 `/shared/drift/reference/l3_entry.parquet`을 준비합니다.

FastAPI 서비스가 준비되면 리플레이 Job을 생성합니다. 반환된 Job 이름으로 완료를 확인하고 Evidently Job을 실행합니다.

```powershell
$replayJob = kubectl --context docker-desktop create -f .\deploy\k8s\bosch-replay-job.yaml -o name
if ($LASTEXITCODE -ne 0) { throw '리플레이 Job 생성에 실패했습니다.' }
kubectl --context docker-desktop -n monitoring wait --for=condition=complete $replayJob --timeout=20m
if ($LASTEXITCODE -ne 0) { throw '리플레이 Job 완료를 확인하지 못했습니다.' }
kubectl --context docker-desktop create -f .\deploy\k8s\evidently-drift-job.yaml
```

Evidently는 `/shared/drift/replay-runs/<실행시각>/latest_summary.json`에 해당 리플레이의 결과를 저장합니다. 전체 검사 리포트는 같은 폴더의 `windows/l3_entry-full-replay/report.html`에 저장됩니다. 같은 리플레이 폴더로 다시 실행하면 기존 전체 검사 결과를 반환합니다. Airflow에서 결과를 연결할 때는 리플레이 실행시각과 `window_id`를 함께 사용해 처리 여부를 판단합니다.
