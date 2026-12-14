"""운영 모델 보관소: MLflow 모델 창고의 champion을 불러와 예측 기능과 운영 기능이 함께 쓴다. 담당: 김형준.

예측(/predict, 박은서)과 버전 응답(/model, 김형준)이 같은 모델을 보도록 모델은 이 모듈 한 곳에서만 불러온다.

    from serving import model_store
    m = model_store.bundle()                    # 예측할 때: m.model, m.version, m.threshold, m.run_id
    model, version = model_store.current()     # 기준 점수가 필요 없을 때
    model_store.load()                          # 시작할 때와 /reload 할 때 (app.py·ops.py가 부름)

재검사 기준 점수(threshold)는 champion 버전의 태그 `recheck_threshold`에서 읽는다(JY가 등록할 때 남김).
태그가 없으면 환경 변수 RECHECK_THRESHOLD, 그것도 없으면 None → 예측 쪽은 HOLD로 판정한다.
"""
import os
import threading
from collections import namedtuple
from datetime import datetime, timezone

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow
from mlflow import MlflowClient

MODEL_NAME = os.getenv("MODEL_NAME", "bosch-l3-risk")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
THRESHOLD_TAG = "recheck_threshold"

Loaded = namedtuple("Loaded", "model version threshold run_id")

_lock = threading.Lock()
_state = {"model": None, "version": None, "run_id": None, "threshold": None, "loaded_at": None, "last_error": None}


class ModelNotLoaded(RuntimeError):
    pass


def _threshold(tags):
    raw = tags.get(THRESHOLD_TAG) or os.getenv("RECHECK_THRESHOLD")
    return float(raw) if raw not in (None, "") else None


def load():
    """champion이 가리키는 버전을 불러온다. 실패하면 예외를 내고, 이미 불러온 모델은 그대로 둔다."""
    try:
        mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{mv.version}")
        threshold = _threshold(mv.tags or {})
    except Exception as e:
        with _lock:
            _state["last_error"] = f"{type(e).__name__}: {e}"
        raise
    with _lock:
        _state.update(model=model, version=int(mv.version), run_id=mv.run_id, threshold=threshold,
                      loaded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), last_error=None)
    return info()


def current():
    """(모델, 버전)을 한 번에 돌려준다. 예측 중에 /reload가 와도 둘이 어긋나지 않는다."""
    with _lock:
        if _state["model"] is None:
            raise ModelNotLoaded("모델을 아직 불러오지 못했습니다")
        return _state["model"], _state["version"]


def bundle():
    """모델, 버전, 기준 점수, run_id를 한 번에 돌려준다. 예측 중에 /reload가 와도 서로 어긋나지 않는다."""
    with _lock:
        if _state["model"] is None:
            raise ModelNotLoaded("모델을 아직 불러오지 못했습니다")
        return Loaded(_state["model"], _state["version"], _state["threshold"], _state["run_id"])


def info():
    with _lock:
        return {"model": MODEL_NAME, "alias": MODEL_ALIAS, "version": _state["version"], "run_id": _state["run_id"],
                "threshold": _state["threshold"], "loaded_at": _state["loaded_at"], "last_error": _state["last_error"]}


def is_loaded():
    with _lock:
        return _state["model"] is not None
