"""Bosch 불량 위험 예측 API. 두 사람이 만든 기능을 묶기만 한다.

- 운영 기능 serving/ops.py (김형준): /health, /model, /reload
- 예측 기능 serving/predict.py (박은서): /predict — 파일이 생기면 자동으로 붙는다. `router` 이름의 APIRouter를 둔다.

실행: uvicorn serving.app:app --port 8000
"""
import importlib
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from serving import model_store, ops

log = logging.getLogger("serving")


@asynccontextmanager
async def lifespan(app):
    try:
        info = model_store.load()
        log.info("모델 준비: %s 버전 %s", info["model"], info["version"])
    except Exception as e:  # 모델 없이도 뜨게 둔다. /health가 503이라 트래픽은 들어오지 않는다.
        log.error("모델을 불러오지 못함: %s", e)
    yield


app = FastAPI(title="Bosch 불량 위험 예측 API", lifespan=lifespan)
app.include_router(ops.router)

try:
    predict = importlib.import_module("serving.predict")  # 박은서
except ModuleNotFoundError as e:
    if e.name != "serving.predict":  # predict.py 안에서 난 오류는 숨기지 않는다
        raise
else:
    app.include_router(predict.router)
