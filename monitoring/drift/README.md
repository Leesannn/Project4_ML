# Bosch L3 진입 드리프트 검사

과거 학습 구간에서 기준 부품 2,000건을 고정하고, 리플레이의 새 L3 진입 부품을 겹치지 않게 1,000건씩 검사합니다. 한 번 실행하면 완료 가능한 다음 한 구간을 처리합니다.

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

- 과거와 최근 양쪽에 실제 측정값이 각각 100개 이상 있는 열에서 PSI를 계산합니다. PSI가 0.10 이상인 열의 비율이 30%를 초과하면 `drift_detected`를 기록합니다.
- 스테이션별 결측률은 해당 스테이션 측정 열의 비어 있는 칸 비율입니다. 기준보다 5%p 이상 오른 스테이션이 있으면 `missing_alert`를 기록합니다.
- 최근 부품이 1,000건에 못 미치면 `waiting`을 출력하고 최신 파일을 유지합니다. 한 구간을 모았지만 비교할 열이 없으면 요약의 `status`는 `insufficient_measurements`이고 `drift_share`는 `null`입니다. 이 경우에도 결측률은 계산합니다.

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

Docker Desktop에서 아래 명령으로 이미지를 만들고 `monitoring`의 일회성 Job을 실행할 수 있습니다.

```powershell
docker build -t bosch-evidently-drift:local .\monitoring\drift
kubectl --context docker-desktop create -f .\deploy\k8s\evidently-drift-job.yaml
```

Job을 실행하려면 `monitoring`의 `evidently-feed` PVC에서 `/shared/feed/requests.jsonl`을 읽을 수 있고, `evidently-drift` PVC에 기준 파일 `/shared/drift/reference/l3_entry.parquet`이 준비돼 있어야 합니다. Airflow가 결과를 읽을 때도 같은 결과를 볼 수 있도록 네임스페이스 사이의 저장소 연결을 팀에서 맞춥니다.
