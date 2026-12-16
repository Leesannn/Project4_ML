"""예측 API의 운영 기능: /health, /model, /reload. 담당: 김형준."""
import hmac
import os

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse

from serving import alerts, model_store

router = APIRouter(tags=["운영"])


@router.get("/health")
def health():
    """살아 있는지와 모델을 불러왔는지. 모델이 없으면 503이라 쿠버네티스 readiness 검사로 쓸 수 있다."""
    info = model_store.info()
    body = {"status": "ok" if model_store.is_loaded() else "no_model", "model": info["model"],
            "version": info["version"], "run_id": info["run_id"]}
    return JSONResponse(body, status_code=200 if model_store.is_loaded() else 503)


@router.get("/model")
def model():
    """지금 예측에 쓰는 모델 이름·별칭·버전·MLflow 실행 번호."""
    return model_store.info()


@router.post("/reload")
def reload(x_reload_token: str | None = Header(default=None)):
    """모델 창고의 champion을 다시 불러온다. 실패하면 기존 모델을 그대로 쓰고 운영 실패 알림을 보낸다.

    RELOAD_TOKEN 환경 변수가 있으면 같은 값을 X-Reload-Token 헤더로 보내야 한다.
    """
    token = os.getenv("RELOAD_TOKEN")
    if token and not hmac.compare_digest(x_reload_token or "", token):
        raise HTTPException(status_code=401, detail="X-Reload-Token이 맞지 않습니다")
    before = model_store.info()["version"]
    try:
        after = model_store.load()
    except Exception as e:
        alerts.notify_ops("model_reload_failed", "api:/reload", "기존 모델로 계속 서비스 중. 모델 창고 확인",
                          kept_version=before, error=type(e).__name__)
        raise HTTPException(status_code=503, detail={"message": "모델을 다시 불러오지 못해 기존 모델을 계속 씁니다",
                                                     "kept_version": before, "error": type(e).__name__})
    return {"previous_version": before, "version": after["version"], "changed": before != after["version"],
            "run_id": after["run_id"], "loaded_at": after["loaded_at"]}
