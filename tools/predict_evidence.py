"""/predict 증빙 만들기. 담당: 박은서.

    python -m tools.predict_evidence setup            # 시험용 모델을 모델 창고에 bosch-l3-risk champion 으로 등록
    python -m tools.predict_evidence run [주소]       # 켜 둔 API에 요청을 보내 evidence/predict/<시각>.json 저장

setup 은 MLFLOW_TRACKING_URI 의 모델 창고를 쓴다. 진짜 champion 이 있는 창고에는 하지 말 것(시험용 창고에서만).
run 은 S1 응답 모양, S2 거절(422), S3 HOLD, 정상 빈칸을 한 번에 확인한다. 기본 주소 http://127.0.0.1:8000
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import httpx

from tests.predict_cases import GOOD, HOLD_CASES, MID, OK_CASES, REJECT_CASES


def setup():
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    from mlflow import MlflowClient
    from tests.predict_cases import make_model

    name = os.getenv("MODEL_NAME", "bosch-l3-risk")
    mlflow.set_experiment("bosch-predict-evidence")
    with mlflow.start_run(run_name="predict-test-model"):
        info = mlflow.sklearn.log_model(make_model(), name="model", registered_model_name=name,
                                        skops_trusted_types=["sklearn.tree._tree.Tree"])
    version = str(info.registered_model_version)
    client = MlflowClient()
    client.set_model_version_tag(name, version, "recheck_threshold", "0.5")
    client.set_model_version_tag(name, version, "fake", "true")
    client.set_registered_model_alias(name, "champion", version)
    print(json.dumps({"model": name, "version": int(version)}))


def check(kind, status, body, words=None, field=None):
    if kind == "accept":
        return status == 200 and body.get("decision") in ("RECHECK", "PASS")
    if kind == "reject":
        return status == 422 and any(p["field"] == field for p in body.get("problems", []))
    if kind == "hold":
        return status == 200 and body.get("decision") == "HOLD" and words in (body.get("reason") or "")
    return False


def run(url):
    cases = [("S1", "응답 모양 (L3 진입)", GOOD, "accept", "200, contract 모양, RECHECK 또는 PASS", {}),
             ("S1", "L3 중간 지점", MID, "hold", "200, HOLD (L3 중간 모델 아직 연결 안 됨)",
              {"words": "bosch-l3-mid-risk"})]
    cases += [("S2", n, b, "reject", f"422, 문제 칸 {f}", {"field": f}) for n, b, f in REJECT_CASES]
    cases += [("S3", n, b, "hold", f"200, HOLD, 이유에 '{w}'", {"words": w}) for n, b, w in HOLD_CASES]
    cases += [("S3", n, b, "accept", "200, 정상 빈칸이라 점수 매김", {}) for n, b in OK_CASES]
    records, passed = [], 0
    for step, name, body, kind, expected, extra in cases:
        r = httpx.post(f"{url}/predict", json=body, timeout=30)
        out = r.json()
        ok = check(kind, r.status_code, out, **extra)
        passed += ok
        records.append({"step": step, "case": name, "input": body, "expected": expected,
                        "actual": {"status": r.status_code, "body": out}, "pass": ok,
                        "run_at": datetime.now().isoformat(timespec="seconds"), "mlflow_run_id": None})
    model = httpx.get(f"{url}/model", timeout=10).json()
    for rec in records:
        rec["mlflow_run_id"] = model.get("run_id")
    out = Path("evidence/predict") / (datetime.now().strftime("%Y%m%d_%H%M%S") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"api": url, "model": model, "passed": passed, "total": len(records),
                               "cases": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{passed}/{len(records)} 통과 -> {out}")
    return passed == len(records)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "setup":
        setup()
    elif cmd == "run":
        sys.exit(0 if run(sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000") else 1)
    else:
        raise SystemExit(f"알 수 없는 명령: {cmd}")
