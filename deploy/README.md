# Docker Desktop 쿠버네티스 배포와 모니터링

통합 PC에서 네임스페이스를 준비하고 FastAPI를 배포한 뒤, Grafana에서 노드의 CPU와 메모리를 확인하는 절차입니다. Docker Desktop의 Kubernetes를 켜고, 저장소 루트에서 PowerShell을 열어 실행합니다.

## 1. 네임스페이스 준비

```powershell
foreach ($ns in 'mlops', 'airflow', 'serving', 'monitoring') {
  kubectl --context docker-desktop create namespace $ns --dry-run=client -o yaml |
    kubectl --context docker-desktop apply -f -
}
```

## 2. FastAPI 배포 확인

[배포 설정](k8s/bosch-serving.yaml)은 `serving`에 `bosch-serving` Deployment와 Service를 만들고, FastAPI가 클러스터 내부의 `http://mlflow.mlops.svc.cluster.local:5000`을 사용하도록 설정합니다.

기존 배포에 사용한 이미지는 `bosch-serving:9d4c8f1`입니다. 설정에 `imagePullPolicy: Never`가 지정되어 있으므로 통합 PC의 Docker Desktop에 `image` 항목과 같은 이름과 태그의 이미지가 있어야 합니다. 새로 빌드할 경우 `serving/Dockerfile`이 있는 체크아웃의 저장소 루트에서 아래 명령을 실행하고, YAML의 `image`에 같은 태그를 적습니다.

```powershell
$tag = git rev-parse --short HEAD
docker build -f .\serving\Dockerfile -t "bosch-serving:$tag" .
```

```powershell
kubectl --context docker-desktop apply -f .\deploy\k8s\bosch-serving.yaml
kubectl --context docker-desktop -n serving get deployment/bosch-serving service/bosch-serving
kubectl --context docker-desktop -n serving port-forward deployment/bosch-serving 18000:8000
```

포트 포워딩을 켜 둔 채 `http://127.0.0.1:18000/docs`에서 API 문서를 확인합니다. `http://127.0.0.1:18000/health`가 `200`을 반환하면 모델을 불러와 요청을 받을 준비가 된 상태입니다.

## 3. Prometheus와 Grafana 설치 및 확인

```powershell
helm upgrade --install team-monitoring oci://ghcr.io/prometheus-community/charts/kube-prometheus-stack `
  --version 96.2.1 --kube-context docker-desktop --namespace monitoring `
  --set-string prometheus-node-exporter.hostRootFsMount.mountPropagation=None `
  --wait --timeout 15m
kubectl --context docker-desktop -n monitoring port-forward svc/team-monitoring-grafana 3000:80
```

`mountPropagation=None`은 Docker Desktop에서 node-exporter가 시작되도록 적용한 설정입니다. `http://127.0.0.1:3000`에서 Grafana에 로그인하고 `Node Exporter / Nodes` 대시보드에서 CPU와 메모리 그래프를 확인합니다.
