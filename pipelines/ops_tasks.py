"""Airflow 작업 순서표가 부르는 운영 작업들. Airflow 없이도 불러서 시험할 수 있게 보통 함수로 둔다. 담당: 김형준.

- A3 감시: check_feed, check_api
- A4 재학습: drift_exceeded, run_retrain, judge_and_promote
- A5 롤백: rollback
- 공통: promote, write_evidence

모델 창고 별칭 약속
- champion: 지금 운영 중인 버전
- challenger: 재학습으로 새로 등록된 도전자
- previous: champion이 바뀌기 직전 버전. promote()가 champion을 옮길 때 함께 남긴다. rollback()이 이 버전으로 되돌린다.
"""
import json
import os
import shlex
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import httpx
from mlflow import MlflowClient

MODEL_NAME = os.getenv("MODEL_NAME", "bosch-l3-risk")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
FEED_REQUIRED_KEYS = ("Id", "l3_entry_time", "stations")  # 월요일 약속(예측 API 질문)에 맞춰 바꾼다


class FeedError(RuntimeError):
    """피드가 끊겼거나 형식이 깨짐. Airflow가 재시도한다."""


class CheckFailed(RuntimeError):
    """대조 결과가 기대와 다름. 재시도해도 바뀌지 않으므로 바로 실패시킨다."""


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_evidence(scenario, input_, expected, actual, mlflow_run_id=None, evidence_dir=None):
    """팀 약속: evidence/<시나리오>/<시각>.json 에 입력, 기대 결과, 실제 결과, 실행 시각, MLflow 실행 번호."""
    root = Path(evidence_dir or os.getenv("EVIDENCE_DIR", "evidence")) / scenario
    root.mkdir(parents=True, exist_ok=True)
    ts = now_iso()
    rec = {"scenario": scenario, "executed_at": ts, "input": input_, "expected": expected, "actual": actual,
           "mlflow_run_id": mlflow_run_id}
    path = root / f"{ts.replace(':', '')}.json"
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------- A3 감시
def check_feed(feed_dir, max_age_seconds=600):
    """피드 폴더에서 가장 최근 묶음 파일(*.jsonl)을 확인한다.

    - 파일이 없거나 max_age_seconds보다 오래됐으면: 피드 누락
    - 한 줄이라도 JSON이 아니거나 필수 키가 없으면: 형식 오류
    정상이면 묶음 정보를 돌려준다.
    """
    files = sorted(Path(feed_dir).glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FeedError(f"피드 누락: {feed_dir}에 묶음 파일이 없습니다")
    newest = files[-1]
    age = time.time() - newest.stat().st_mtime
    if age > max_age_seconds:
        raise FeedError(f"피드 누락: 마지막 묶음 {newest.name}이 {age:.0f}초 전 것입니다(기준 {max_age_seconds}초)")
    n = 0
    with open(newest, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                raise FeedError(f"형식 오류: {newest.name} {i}번째 줄이 JSON이 아닙니다")
            missing = [k for k in FEED_REQUIRED_KEYS if k not in row]
            if missing:
                raise FeedError(f"형식 오류: {newest.name} {i}번째 줄에 {missing}이 없습니다")
            n += 1
    if n == 0:
        raise FeedError(f"형식 오류: {newest.name}이 비어 있습니다")
    return {"file": newest.name, "rows": n, "age_seconds": round(age)}


def check_api(api_url=None):
    """예측 API가 살아 있고 모델을 불러왔는지."""
    url = (api_url or API_URL).rstrip("/") + "/health"
    try:
        r = httpx.get(url, timeout=5)
    except httpx.HTTPError as e:
        raise FeedError(f"API 응답 없음: {url} ({type(e).__name__})")
    if r.status_code != 200:
        raise FeedError(f"API 상태 이상: {url} → {r.status_code} {r.text[:200]}")
    return r.json()


# ---------------------------------------------------------------- 공통: 승격
def _aliases(client, name):
    return dict(client.get_registered_model(name).aliases)


def promote(version, client=None, name=None):
    """champion을 version으로 옮기고, 옮기기 전 champion을 previous로 남긴다."""
    client, name = client or MlflowClient(), name or MODEL_NAME
    old = _aliases(client, name).get("champion")
    if old is not None and str(old) == str(version):
        return {"champion": int(version), "previous": None, "changed": False}
    if old is not None:
        client.set_registered_model_alias(name, "previous", str(old))
    client.set_registered_model_alias(name, "champion", str(version))
    return {"champion": int(version), "previous": int(old) if old is not None else None, "changed": True}


def reload_api(api_url=None):
    url = (api_url or API_URL).rstrip("/")
    headers = {"X-Reload-Token": os.environ["RELOAD_TOKEN"]} if os.getenv("RELOAD_TOKEN") else {}
    r = httpx.post(url + "/reload", headers=headers, timeout=60)
    if r.status_code != 200:
        raise CheckFailed(f"/reload 실패: {r.status_code} {r.text[:300]}")
    return r.json()


def api_model_version(api_url=None):
    r = httpx.get((api_url or API_URL).rstrip("/") + "/model", timeout=5)
    r.raise_for_status()
    return r.json()["version"]


# ---------------------------------------------------------------- A5 롤백
def rollback(api_url=None, client=None, name=None, sample=None):
    """champion을 previous(없으면 champion보다 작은 버전 중 가장 큰 것)로 되돌리고, API를 다시 불러와 대조한다.

    sample: 대표 입력(dict). 주면 /predict 응답의 모델 버전도 대조한다(예측 기능이 붙은 뒤).
    """
    client, name = client or MlflowClient(), name or MODEL_NAME
    al = _aliases(client, name)
    if "champion" not in al:
        raise CheckFailed("champion 별칭이 없습니다")
    bad = int(al["champion"])
    target = int(al["previous"]) if "previous" in al and int(al["previous"]) != bad else None
    if target is None:
        lower = [int(v.version) for v in client.search_model_versions(f"name='{name}'") if int(v.version) < bad]
        if not lower:
            raise CheckFailed(f"되돌릴 이전 버전이 없습니다(현재 champion {bad})")
        target = max(lower)
    api_before = api_model_version(api_url)
    client.set_registered_model_alias(name, "champion", str(target))
    client.set_registered_model_alias(name, "previous", str(bad))  # 한 번 더 롤백하면 다시 돌아오게
    client.set_model_version_tag(name, str(bad), "rolled_back_at", now_iso())
    reloaded = reload_api(api_url)
    api_after = api_model_version(api_url)
    actual = {"registry_champion": int(client.get_model_version_by_alias(name, "champion").version),
              "api_version_before": api_before, "api_version_after": api_after, "reload": reloaded}
    if sample is not None:
        r = httpx.post((api_url or API_URL).rstrip("/") + "/predict", json=sample, timeout=10)
        r.raise_for_status()
        actual["sample_prediction"] = r.json()
    ok = actual["registry_champion"] == target and api_after == target and (
        sample is None or actual["sample_prediction"].get("model_version") == target)
    evidence = write_evidence("rollback", {"from_version": bad, "sample": sample},
                              {"champion": target, "api_version": target}, actual)
    if not ok:
        raise CheckFailed(f"롤백 대조 실패: {actual} (증빙 {evidence})")
    return {"from": bad, "to": target, "evidence": evidence}


# ---------------------------------------------------------------- A4 재학습
def drift_exceeded(report_path, thresholds):
    """드리프트 요약(P4, 황유민)을 읽어 기준을 넘은 항목을 돌려준다. 빈 dict면 재학습하지 않는다.

    report_path: {"<기준 이름>": 값, ...} 모양의 JSON. 기준 이름은 화요일 약속으로 정한다.
    thresholds: {"<기준 이름>": 넘으면 재학습할 값}
    """
    summary = json.loads(Path(report_path).read_text(encoding="utf-8"))
    over = {k: summary[k] for k, limit in thresholds.items() if k in summary and summary[k] > limit}
    missing = [k for k in thresholds if k not in summary]
    if missing:
        raise CheckFailed(f"드리프트 요약에 {missing}이 없습니다: {report_path}")
    return over


def run_retrain(command):
    """재학습 명령을 실행한다. 명령은 새 모델을 모델 창고에 등록하고 마지막 줄에 {"version": N}을 찍어야 한다.

    실제 명령은 JY·설호현의 학습 코드(최종 학습과 같은 설정)를 쓰고, 여기서는 실행과 결과 받기만 맡는다.
    """
    out = subprocess.run(shlex.split(command), capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise CheckFailed(f"재학습 실패({out.returncode}): {out.stderr[-500:]}")
    last = [ln for ln in out.stdout.splitlines() if ln.strip()][-1]
    version = int(json.loads(last)["version"])
    MlflowClient().set_registered_model_alias(MODEL_NAME, "challenger", str(version))
    return version


def judge_and_promote(challenger, metric="val_recall_at_5", margin=0.0, client=None, name=None):
    """같은 검증 지표로 challenger와 champion을 비교해 승격 또는 보류한다.

    지표는 각 모델 버전의 태그(metric)에서 읽는다. 등록할 때 같은 검증 구간으로 계산해 붙여 둔다.
    challenger가 champion보다 margin 넘게 높을 때만 승격(안내서: 흔들림보다 작은 차이는 동률).
    JY의 승격·보류 심사(M4)가 나오면 그 판정 함수로 바꾼다.
    """
    client, name = client or MlflowClient(), name or MODEL_NAME
    champ = client.get_model_version_by_alias(name, "champion")
    chall = client.get_model_version(name, str(challenger))
    a, b = float(champ.tags[metric]), float(chall.tags[metric])
    promoted = b > a + margin
    verdict = {"champion": int(champ.version), "challenger": int(challenger), "metric": metric,
               "champion_score": a, "challenger_score": b, "margin": margin,
               "decision": "promote" if promoted else "hold"}
    client.set_model_version_tag(name, str(challenger), "judgement", verdict["decision"])
    if promoted:
        verdict["promote"] = promote(challenger, client, name)
    write_evidence("promotion", {"challenger": int(challenger), "metric": metric, "margin": margin},
                   {"rule": f"challenger > champion + {margin}이면 승격"}, verdict)
    return verdict
