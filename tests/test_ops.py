"""운영 기능(/health·/model·/reload), 알림, 롤백, 승격·보류, 피드 감시 시험. 담당: 김형준.

실행: python -m pytest tests/test_ops.py -q   (MLflow는 임시 폴더의 SQLite를 쓴다)
"""
import json
import os
import time

import pytest


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setenv("ALERT_LOG", str(tmp_path / "alerts.jsonl"))
    monkeypatch.setenv("EVIDENCE_DIR", str(tmp_path / "evidence"))
    for k in ("ALERT_WEBHOOK_RISK", "ALERT_WEBHOOK_OPS", "RELOAD_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    import mlflow
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    from pipelines import fake_models
    vers = fake_models.setup()
    from serving import model_store
    model_store._state.update(model=None, version=None, run_id=None, loaded_at=None, last_error=None)
    return tmp_path, vers


@pytest.fixture()
def api(env, monkeypatch):
    """TestClient를 실제 서버처럼 쓰도록 ops_tasks의 httpx 호출을 TestClient로 돌린다."""
    from fastapi.testclient import TestClient
    from pipelines import ops_tasks
    from serving.app import app
    with TestClient(app) as c:
        for fn in ("get", "post"):
            monkeypatch.setattr(ops_tasks.httpx, fn, lambda url, *a, _f=fn, **k: getattr(c, _f)(
                url.replace("http://api", ""), **{x: y for x, y in k.items() if x != "timeout"}))
        yield c


def alerts_log(tmp_path):
    p = tmp_path / "alerts.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_health_and_model_report_champion(env, api):
    _, vers = env
    h = api.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "ok" and h.json()["version"] == vers["champion"]
    m = api.get("/model").json()
    assert m["model"] == "bosch-l3-risk" and m["alias"] == "champion" and m["version"] == vers["champion"]


def test_health_is_503_without_model(env, monkeypatch):
    from fastapi.testclient import TestClient
    from mlflow import MlflowClient
    from serving.app import app
    MlflowClient().delete_registered_model_alias("bosch-l3-risk", "champion")
    with TestClient(app) as c:
        r = c.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "no_model"


def test_reload_follows_champion(env, api):
    from mlflow import MlflowClient
    _, vers = env
    MlflowClient().set_registered_model_alias("bosch-l3-risk", "champion", str(vers["previous"]))
    assert api.get("/model").json()["version"] == vers["champion"]  # 아직 예전 모델
    r = api.post("/reload").json()
    assert r == {**r, "previous_version": vers["champion"], "version": vers["previous"], "changed": True}
    assert api.get("/model").json()["version"] == vers["previous"]


def test_reload_failure_keeps_model_and_alerts(env, api):
    from mlflow import MlflowClient
    tmp, vers = env
    MlflowClient().delete_registered_model_alias("bosch-l3-risk", "champion")
    r = api.post("/reload")
    assert r.status_code == 503 and r.json()["detail"]["kept_version"] == vers["champion"]
    assert api.get("/health").json()["version"] == vers["champion"]  # 계속 서비스
    assert [a["kind"] for a in alerts_log(tmp)] == ["model_reload_failed"]


def test_reload_token(env, api, monkeypatch):
    monkeypatch.setenv("RELOAD_TOKEN", "t0ken")
    assert api.post("/reload").status_code == 401
    assert api.post("/reload", headers={"X-Reload-Token": "t0ken"}).status_code == 200


def test_rollback_goes_to_previous_and_api_matches(env, api):
    from mlflow import MlflowClient
    from pipelines import ops_tasks
    tmp, vers = env
    res = ops_tasks.rollback(api_url="http://api")
    assert res["from"] == vers["champion"] and res["to"] == vers["previous"]
    c = MlflowClient()
    assert int(c.get_model_version_by_alias("bosch-l3-risk", "champion").version) == vers["previous"]
    assert api.get("/model").json()["version"] == vers["previous"]
    ev = json.loads(open(res["evidence"]).read())
    assert ev["expected"]["api_version"] == ev["actual"]["api_version_after"] == vers["previous"]
    # 한 번 더 되돌리면 원래 버전으로 돌아온다
    assert ops_tasks.rollback(api_url="http://api")["to"] == vers["champion"]


def test_promote_keeps_previous_and_hold_keeps_champion(env):
    from mlflow import MlflowClient
    from pipelines import fake_models, ops_tasks
    _, vers = env
    weak = fake_models.register(30, 0.066)   # champion 0.065보다 0.001 높음 → 흔들림 안이라 보류
    v = ops_tasks.judge_and_promote(weak, margin=0.007)
    assert v["decision"] == "hold"
    c = MlflowClient()
    assert int(c.get_model_version_by_alias("bosch-l3-risk", "champion").version) == vers["champion"]
    strong = fake_models.register(31, 0.090)
    v = ops_tasks.judge_and_promote(strong, margin=0.007)
    assert v["decision"] == "promote"
    al = dict(c.get_registered_model("bosch-l3-risk").aliases)
    assert int(al["champion"]) == strong and int(al["previous"]) == vers["champion"]


def test_notify_risk_writes_message_fields(env):
    from serving import alerts
    tmp, _ = env
    alerts.notify_risk(1234, 0.91, "재검사", 2)
    a = alerts_log(tmp)[0]
    assert a["channel"] == "risk" and a["target"] == "1234" and a["action"] and a["ts"] and a["delivered"] is None


def test_check_feed(env):
    from pipelines import ops_tasks
    tmp, _ = env
    feed = tmp / "feed"
    feed.mkdir()
    with pytest.raises(ops_tasks.FeedError, match="피드 누락"):
        ops_tasks.check_feed(feed)
    (feed / "b1.jsonl").write_text('{"Id": 1, "l3_entry_time": 1.0, "stations": {}}\n')
    assert ops_tasks.check_feed(feed)["rows"] == 1
    (feed / "b2.jsonl").write_text('{"Id": 2}\n')
    with pytest.raises(ops_tasks.FeedError, match="형식 오류"):
        ops_tasks.check_feed(feed)
    old = time.time() - 3600
    os.utime(feed / "b2.jsonl", (old, old))
    os.utime(feed / "b1.jsonl", (old, old))
    with pytest.raises(ops_tasks.FeedError, match="피드 누락"):
        ops_tasks.check_feed(feed, max_age_seconds=600)


def test_drift_exceeded(env):
    from pipelines import ops_tasks
    tmp, _ = env
    p = tmp / "drift.json"
    p.write_text(json.dumps({"drift_share": 0.4, "missing_rate_change": 0.01}))
    assert ops_tasks.drift_exceeded(p, {"drift_share": 0.3, "missing_rate_change": 0.05}) == {"drift_share": 0.4}
    with pytest.raises(ops_tasks.CheckFailed):
        ops_tasks.drift_exceeded(p, {"psi": 0.2})


def test_bundle_reads_threshold_tag(env, monkeypatch):
    from mlflow import MlflowClient
    from serving import model_store
    _, vers = env
    monkeypatch.delenv("RECHECK_THRESHOLD", raising=False)
    model_store.load()
    assert model_store.bundle().threshold is None  # 태그 없음 → 예측 쪽은 HOLD
    MlflowClient().set_model_version_tag("bosch-l3-risk", str(vers["champion"]), "recheck_threshold", "0.42")
    model_store.load()
    m = model_store.bundle()
    assert (m.version, m.threshold) == (vers["champion"], 0.42) and model_store.info()["threshold"] == 0.42
    assert hasattr(m.model, "predict_proba")
