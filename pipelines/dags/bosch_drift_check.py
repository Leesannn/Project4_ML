"""완료된 리플레이의 L3 진입 부품 전체를 Evidently로 점검한다."""

import hashlib
import json
import logging
import re
import time
from datetime import timedelta
from pathlib import Path, PurePosixPath

import yaml
from airflow.sdk import Param, dag, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException

REPO_ROOT = Path(__file__).resolve().parents[2]
REPLAY_JOB = REPO_ROOT / "deploy" / "k8s" / "bosch-replay-job.yaml"
DRIFT_JOB = REPO_ROOT / "deploy" / "k8s" / "evidently-drift-job.yaml"
CONNECTION_ID = "kubernetes_default"
REPLAY_ROOT = PurePosixPath("/shared/feed/replay")
DRIFT_ROOT = PurePosixPath("/shared/drift")
WINDOW_ID = "l3_entry-full-replay"
REPLAY_RESULT = re.compile(r"요청 (\d+)건, 기대와 다른 응답 (\d+)건 -> (\S+)\s*$")
POLL_SECONDS = 10
LOG = logging.getLogger(__name__)

# 요약은 결과 PVC를 읽기 전용으로 연결한 Pod에서 읽는다.
READ_SUMMARY = (
    "import json, sys; from pathlib import Path; "
    "print(json.dumps(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')), ensure_ascii=False))"
)


def kube_clients():
    # provider가 없는 환경에서도 DAG 목록이 깨지지 않도록 태스크 안에서 불러온다.
    from airflow.providers.cncf.kubernetes.hooks.kubernetes import KubernetesHook

    hook = KubernetesHook(conn_id=CONNECTION_ID)
    return hook.batch_v1_client, hook.core_v1_client


def run_key() -> str:
    # 재시도에서도 같은 Job 이름과 공유 볼륨 경로를 사용한다.
    return hashlib.sha256(get_current_context()["ti"].run_id.encode("utf-8")).hexdigest()[:12]


def job_manifest(path: Path, name: str, key: str, **overrides: str) -> dict:
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    metadata = manifest["metadata"]
    metadata.pop("generateName", None)
    metadata["name"] = name
    metadata.setdefault("labels", {}).update({"app.kubernetes.io/managed-by": "airflow", "bosch/airflow-run": key})
    args = manifest["spec"]["template"]["spec"]["containers"][0]["args"]
    for option, value in overrides.items():
        args[args.index("--" + option.replace("_", "-")) + 1] = value
    return manifest


def ensure_created(create, namespace: str, body: dict) -> bool:
    from kubernetes.client.exceptions import ApiException

    try:
        create(namespace=namespace, body=body)
    except ApiException as error:
        if error.status != 409:
            raise
        LOG.info("Reusing %s/%s created by an earlier attempt", namespace, body["metadata"]["name"])
        return False
    LOG.info("Created %s/%s", namespace, body["metadata"]["name"])
    return True


def wait_for_job(batch, namespace: str, name: str, timeout: timedelta) -> None:
    deadline = time.monotonic() + timeout.total_seconds()
    while True:
        conditions = batch.read_namespaced_job_status(name, namespace).status.conditions or []
        for condition in conditions:
            if condition.status != "True":
                continue
            if condition.type == "Complete":
                return
            if condition.type == "Failed":
                raise RuntimeError(
                    f"Job {namespace}/{name} failed ({condition.reason}: {condition.message}). "
                    "Check its pod logs, then trigger a new DAG run."
                )
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Job {namespace}/{name} did not finish within {timeout}.")
        time.sleep(POLL_SECONDS)


def read_pod_log(core, namespace: str, pod_name: str) -> str:
    # JSON 한 줄 전체를 Kubernetes 클라이언트가 Python 문자열 표현으로 바꾸지 않게 한다.
    response = core.read_namespaced_pod_log(pod_name, namespace, _preload_content=False)
    try:
        return response.data.decode("utf-8")
    finally:
        response.close()
        response.release_conn()


def job_logs(core, namespace: str, name: str) -> str:
    pods = core.list_namespaced_pod(namespace, label_selector=f"job-name={name}").items
    succeeded = [pod for pod in pods if pod.status.phase == "Succeeded"]
    if not succeeded:
        raise RuntimeError(f"Job {namespace}/{name} completed, but its succeeded pod is no longer available.")
    pod = max(succeeded, key=lambda item: item.metadata.creation_timestamp)
    return read_pod_log(core, namespace, pod.metadata.name)


def last_json_line(text: str, source: str) -> dict:
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            result = json.loads(line)
            if isinstance(result, dict):
                return result
    raise RuntimeError(f"{source} did not print a JSON result.")


def summarize_drift(checked: dict, summary: dict | None) -> dict:
    status = checked["status"]
    output = {
        **checked,
        "n_parts": 0,
        "drift_detected": None,
        "missing_alert": None,
        "findings": ["insufficient_data"],
    }
    if status == "no_l3_entries":
        return output
    if (summary is None or summary.get("window_id") != WINDOW_ID or summary.get("checkpoint") != "l3_entry"
            or summary.get("window_size", "missing") is not None or summary.get("status") != status):
        raise RuntimeError("The published summary does not match this completed L3-entry replay check.")

    findings = []
    if status == "insufficient_measurements":
        findings.append("insufficient_data")
    if summary["drift_detected"]:
        findings.append("drift")
    if summary["missing_alert"]:
        findings.append("missing")
    return {
        **output,
        "n_parts": summary["n_parts"],
        "n_drifted_columns": summary["n_drifted_columns"],
        "n_compared_columns": summary["n_compared_columns"],
        "drift_detected": summary["drift_detected"] if status == "completed" else None,
        "drift_share": summary["drift_share"],
        "missing_alert": summary["missing_alert"],
        "missing_alert_stations": sorted(
            station for station, value in summary["missing_by_station"].items() if value["alert"]
        ),
        "findings": findings or ["normal"],
    }


@dag(
    dag_id="bosch_drift_check",
    description="Check all L3-entry parts in one completed FastAPI replay using Evidently on Kubernetes.",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["bosch", "monitoring", "drift"],
    params={
        "replay_timeout_minutes": Param(20, type="integer", minimum=1, description="Wait limit for the replay Job."),
        "drift_timeout_minutes": Param(10, type="integer", minimum=1, description="Wait limit for the Evidently Job."),
    },
)
def bosch_drift_check():
    @task(retries=0, multiple_outputs=False)
    def run_replay() -> dict:
        # 리플레이는 FastAPI 알림을 보낼 수 있으므로 실패해도 자동으로 다시 보내지 않는다.
        params = get_current_context()["params"]
        key = run_key()
        batch, core = kube_clients()
        # Evidently chooses the newest completed replay in its root. Keep that root private to this Run.
        replay_root = REPLAY_ROOT / "airflow" / key
        manifest = job_manifest(REPLAY_JOB, f"bosch-replay-{key}", key, out=str(replay_root))
        namespace = manifest["metadata"]["namespace"]
        name = manifest["metadata"]["name"]
        ensure_created(batch.create_namespaced_job, namespace, manifest)
        wait_for_job(batch, namespace, name, timedelta(minutes=params["replay_timeout_minutes"]))

        logs = job_logs(core, namespace, name).splitlines()
        match = next((found for line in reversed(logs) if (found := REPLAY_RESULT.search(line))), None)
        if match is None:
            raise RuntimeError(f"Replay Job {name} did not report where it saved replay.jsonl.")
        folder = PurePosixPath(match[3])
        if folder.parent != replay_root or not re.fullmatch(r"\d{8}_\d{6}", folder.name):
            raise RuntimeError(f"Replay Job {name} did not save a dated folder in {replay_root}: {folder}")

        result = {"replay_run": folder.name, "job": name, "requests": int(match[1]), "unexpected": int(match[2])}
        LOG.info("Replay finished %s", result)
        if result["unexpected"]:
            LOG.warning("Replay received %d responses that differ from the expected result.", result["unexpected"])
        return result

    @task(retries=1, retry_delay=timedelta(seconds=30), multiple_outputs=False)
    def run_evidently(replay: dict) -> dict:
        params = get_current_context()["params"]
        key = run_key()
        batch, core = kube_clients()
        replay_root = REPLAY_ROOT / "airflow" / key
        drift_root = DRIFT_ROOT / "airflow-runs" / key
        manifest = job_manifest(
            DRIFT_JOB, f"bosch-drift-{key}", key, replay_root=str(replay_root), output=str(drift_root),
        )
        namespace = manifest["metadata"]["namespace"]
        name = manifest["metadata"]["name"]
        ensure_created(batch.create_namespaced_job, namespace, manifest)
        wait_for_job(batch, namespace, name, timedelta(minutes=params["drift_timeout_minutes"]))
        result = last_json_line(job_logs(core, namespace, name), f"Evidently Job {name}")
        LOG.info("Evidently Job %s returned %s", name, result)

        status = result.get("status")
        expected_feed = str(replay_root / replay["replay_run"] / "replay.jsonl")
        if status == "waiting_for_replay":
            raise RuntimeError(f"Evidently did not find the completed replay expected at {expected_feed}.")
        if result.get("replay_file") != expected_feed or result.get("window_id") != WINDOW_ID:
            raise AirflowFailException(f"Evidently did not return the expected full-replay result for {expected_feed}.")
        if status not in {"completed", "insufficient_measurements", "no_l3_entries"}:
            raise AirflowFailException(f"Unexpected Evidently status for a completed replay: {status!r}.")

        output = drift_root / "replay-runs" / replay["replay_run"]
        path = str(output / "latest_summary.json")
        if result.get("latest_summary", path) != path:
            raise AirflowFailException(f"Evidently returned a summary outside the expected location: {path}.")
        return {
            **replay,
            "drift_job": name,
            "status": status,
            "window_id": WINDOW_ID,
            "replay_file": expected_feed,
            "summary_path": path if status != "no_l3_entries" else None,
            "report_path": str(output / "windows" / WINDOW_ID / "report.html") if status != "no_l3_entries" else None,
        }

    @task(retries=1, retry_delay=timedelta(seconds=30), multiple_outputs=False)
    def read_drift_summary(checked: dict) -> dict:
        path = checked["summary_path"]
        if path is None:
            report = summarize_drift(checked, None)
            LOG.warning("No L3-entry parts in replay %s", checked["replay_run"])
            return report

        key = run_key()
        _, core = kube_clients()
        template = yaml.safe_load(DRIFT_JOB.read_text(encoding="utf-8"))
        namespace = template["metadata"]["namespace"]
        pod_spec = template["spec"]["template"]["spec"]
        container = pod_spec["containers"][0]
        name = f"bosch-drift-read-{key}"
        pod = {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": name, "labels": {"app.kubernetes.io/managed-by": "airflow", "bosch/airflow-run": key}},
            "spec": {
                "restartPolicy": "Never",
                "securityContext": pod_spec.get("securityContext"),
                "containers": [{
                    "name": "read-summary",
                    "image": container["image"],
                    "imagePullPolicy": container.get("imagePullPolicy"),
                    "command": ["python", "-c", READ_SUMMARY, path],
                    "securityContext": container.get("securityContext"),
                    "volumeMounts": [{"name": "drift", "mountPath": str(DRIFT_ROOT), "readOnly": True}],
                }],
                "volumes": [volume for volume in pod_spec["volumes"] if volume["name"] == "drift"],
            },
        }
        ensure_created(core.create_namespaced_pod, namespace, pod)

        deadline = time.monotonic() + 300
        while (phase := core.read_namespaced_pod_status(name, namespace).status.phase) not in ("Succeeded", "Failed"):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Pod {namespace}/{name} did not finish reading the summary.")
            time.sleep(POLL_SECONDS)
        logs = read_pod_log(core, namespace, name)
        if phase == "Failed":
            raise RuntimeError(f"Pod {namespace}/{name} could not read the drift summary:\n{logs.strip()}")
        report = summarize_drift(checked, last_json_line(logs, f"Pod {name}"))
        core.delete_namespaced_pod(name, namespace)
        if report["findings"] != ["normal"]:
            LOG.warning("Replay %s needs attention: %s", checked["replay_run"], report["findings"])
        LOG.info("Drift check result %s", json.dumps(report, ensure_ascii=False))
        return report

    read_drift_summary(run_evidently(run_replay()))


drift_check_dag = bosch_drift_check()
