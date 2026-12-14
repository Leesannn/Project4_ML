# 황유민 | Bosch 생산 라인 불량 분류

Bosch 생산 라인 데이터에서 scikit-learn 모델 설정 12개를 비교하고, 불량 클래스의 검증 F1이 가장 높은 설정과 판정 기준선을 선택했습니다. 정답은 `train_numeric.csv`의 `Response`입니다.

## 초기 기준선 결과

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

## 초기 기준선 실행

[Kaggle Bosch 데이터](https://www.kaggle.com/competitions/bosch-production-line-performance/data)를 받아 압축을 풉니다. Python 3.13 환경에서 이 폴더를 작업 디렉터리로 사용합니다.

```powershell
python -m pip install -r requirements.txt
python scripts/bosch_failure_baseline.py --data-dir "<Bosch 데이터 폴더>" --output-dir reports
```

`--export-splits` 옵션을 사용하면 학습·검증·최종 평가별 시험지와 정답지를 로컬에 저장할 수 있습니다.

## 팀 안내서 기준 로지스틱 회귀 검증

L3 진입 직전의 공정 기록으로 같은 로지스틱 회귀 설정 12개를 두 시간순 검증 구간에서 평가했습니다. 위험 점수 상위 5%를 재검사 대상으로 정했습니다.

| 구간 | 시작 시각 | 검증 부품 | 실제 불량 | 후보 04의 포착 수 | 후보 04의 재현율 |
| --- | --- | ---: | ---: | ---: | ---: |
| 검증 1회차 | `875.70 ≤ 시작 < 1086.56` | 176,264 | 988 | 52 | 5.26% |
| 검증 2회차 | `1086.56 ≤ 시작 < 1356.08` | 180,745 | 577 | 27 | 4.68% |

가장 높은 평균 재현율은 후보 04(`alpha=3`, `class_weight=balanced`, `max_iter=300`)의 **4.97%**였습니다. 검증 두 회차에서 모두 무작위 5%와 S24 기준을 넘긴 후보가 없어 최종 모델로 채택하지 않았습니다. 최종 평가 구간은 보류했습니다.

- [검증 보고서 PDF](results/hwang_logistic/report_hwang_logistic.pdf)
- [후보별 결과표 24행](results/hwang_logistic/candidates.csv)
- [탐색 설정](results/hwang_logistic/config.yaml) · [후보 판정](results/hwang_logistic/selected.json) · [실행 환경과 분할 확인](results/hwang_logistic/run_info.json)

## Kubernetes 모니터링 설치

Docker Desktop에서 Kubernetes를 켜고 Helm과 `kubectl`을 준비합니다. 아래 명령은 `docker-desktop` 클러스터에서 실행합니다.

### 팀 네임스페이스 만들기

```powershell
kubectl --context docker-desktop get nodes
foreach ($ns in 'mlops', 'airflow', 'serving', 'monitoring') {
    kubectl --context docker-desktop create namespace $ns --dry-run=client -o yaml |
        kubectl --context docker-desktop apply -f -
}
kubectl --context docker-desktop get namespaces
```

노드가 `Ready`이고 네임스페이스 네 곳이 `Active`인지 확인합니다.

### Prometheus와 Grafana 설치

```powershell
helm upgrade --install team-monitoring oci://ghcr.io/prometheus-community/charts/kube-prometheus-stack `
  --version 96.2.1 --kube-context docker-desktop --namespace monitoring `
  --set-string prometheus-node-exporter.hostRootFsMount.mountPropagation=None `
  --wait --timeout 15m

kubectl --context docker-desktop -n monitoring get pods
```

`mountPropagation=None`은 Docker Desktop에서 `node-exporter`가 루트 파일시스템 마운트 오류로 시작되지 않는 문제를 해결하기 위한 값입니다. 기존 연결에서 지표를 수집할 수 있으며, 나중에 노드에 연결되는 새 마운트 변경은 컨테이너에 전파되지 않습니다. [node-exporter 차트 설정](https://github.com/prometheus-community/helm-charts/blob/main/charts/prometheus-node-exporter/values.yaml) · [Kubernetes 마운트 전파 설명](https://kubernetes.io/docs/concepts/storage/volumes/#mount-propagation)

### Grafana에서 확인

```powershell
kubectl --context docker-desktop -n monitoring port-forward svc/team-monitoring-grafana 3000:80
```

이 창을 열어 둔 상태에서 [Grafana](http://localhost:3000)에 접속합니다. 로그인 아이디는 `admin`이고, 초기 비밀번호는 별도 PowerShell 창에서 조회할 수 있습니다.

```powershell
$encoded = kubectl --context docker-desktop -n monitoring get secret team-monitoring-grafana -o jsonpath='{.data.admin-password}'
[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($encoded))
```

**Dashboards → `Node Exporter / Nodes`**에서 CPU·메모리 그래프를 확인합니다. 시연 증빙에는 대시보드 화면, 실행 시각, 기대 결과와 실제 결과를 남깁니다.
