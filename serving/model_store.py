"""운영 모델 보관소: MLflow 모델 창고의 champion을 불러와 예측 기능과 운영 기능이 함께 쓴다. 담당: 김형준.

예측(/predict, 박은서)과 버전 응답(/model, 김형준)이 같은 모델을 보도록 모델은 이 모듈 한 곳에서만 불러온다.
모델 여러 개를 이름으로 들고 있다. 기본 모델(MODEL_NAME)은 예전처럼 이름 없이도 쓸 수 있다.

    from serving import model_store
    m = model_store.bundle()                              # 기본 모델(bosch-l3-risk): m.model, m.version, m.threshold, m.run_id
    m = model_store.bundle(name="bosch-l3-mid-risk")      # 이름으로 고르기. 못 불러왔으면 ModelNotLoaded
    model, version = model_store.current()               # 기준 점수가 필요 없을 때 (기본 모델)
    model_store.load()                                    # 시작할 때와 /reload 할 때 (app.py·ops.py가 부름)

불러올 모델 목록은 환경 변수 MODEL_NAMES(쉼표로 구분)로 정한다. 기본값은 bosch-l3-risk,bosch-l3-mid-risk.
모델이 늘어나면 MODEL_NAMES에 이름만 더하면 된다. 기본 모델은 목록에 없어도 항상 불러온다.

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


def _configured_names():
    raw = os.getenv("MODEL_NAMES", "bosch-l3-risk,bosch-l3-mid-risk")
    names = [n.strip() for n in raw.split(",") if n.strip()]
    return [MODEL_NAME] + [n for n in names if n != MODEL_NAME]


MODEL_NAMES = _configured_names()

Loaded = namedtuple("Loaded", "model version threshold run_id")

_lock = threading.Lock()


def _empty():
    return {"model": None, "version": None, "run_id": None, "threshold": None, "loaded_at": None, "last_error": None}


_models = {name: _empty() for name in MODEL_NAMES}
_state = _models[MODEL_NAME]  # 기본 모델 상태 (예전 코드·시험이 직접 보는 이름)


class ModelNotLoaded(RuntimeError):
    pass


def _threshold(tags):
    raw = tags.get(THRESHOLD_TAG) or os.getenv("RECHECK_THRESHOLD")
    return float(raw) if raw not in (None, "") else None


def _load_one(name):
    """name의 champion 버전을 불러와 상태를 바꾼다. 실패하면 예외를 내고, 이미 불러온 모델은 그대로 둔다."""
    try:
        mv = MlflowClient().get_model_version_by_alias(name, MODEL_ALIAS)
        model = mlflow.sklearn.load_model(f"models:/{name}/{mv.version}")
        threshold = _threshold(mv.tags or {})
    except Exception as e:
        with _lock:
            _models.setdefault(name, _empty())["last_error"] = f"{type(e).__name__}: {e}"
        raise
    with _lock:
        _models.setdefault(name, _empty()).update(
            model=model, version=int(mv.version), run_id=mv.run_id, threshold=threshold,
            loaded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), last_error=None)


def load(name=None):
    """모델을 불러온다.

    name 없이 부르면 목록의 모든 모델을 불러온다. 기본 모델이 실패하면 예외를 낸다(예전과 같음).
    다른 모델이 실패하면 그 모델만 이전 상태로 두고 last_error에 남긴다(그 모델을 고르면 ModelNotLoaded).
    name을 주면 그 모델 하나만 불러오고, 실패하면 예외를 낸다.
    """
    if name is not None:
        _load_one(name)
        return info(name)
    _load_one(MODEL_NAME)
    for other in MODEL_NAMES[1:]:
        try:
            _load_one(other)
        except Exception:
            pass  # last_error에 남았다. /model 응답의 models 에서 확인
    return info()


def _get(name):
    name = name or MODEL_NAME
    with _lock:
        st = _models.get(name)
        if st is None:
            raise ModelNotLoaded(f"모르는 모델 이름입니다: {name} (MODEL_NAMES에 추가해야 불러옵니다)")
        if st["model"] is None:
            why = f" ({st['last_error']})" if st["last_error"] else ""
            raise ModelNotLoaded(f"모델 {name}을(를) 아직 불러오지 못했습니다{why}")
        return dict(st)


def current(name=None):
    """(모델, 버전)을 한 번에 돌려준다. 예측 중에 /reload가 와도 둘이 어긋나지 않는다."""
    st = _get(name)
    return st["model"], st["version"]


def bundle(name=None):
    """모델, 버전, 기준 점수, run_id를 한 번에 돌려준다. name이 없으면 기본 모델.

    목록에 없는 이름이거나 아직 불러오지 못한 모델이면 ModelNotLoaded.
    """
    st = _get(name)
    return Loaded(st["model"], st["version"], st["threshold"], st["run_id"])


def _info_of(name, st):
    return {"model": name, "alias": MODEL_ALIAS, "version": st["version"], "run_id": st["run_id"],
            "threshold": st["threshold"], "loaded_at": st["loaded_at"], "last_error": st["last_error"]}


def info(name=None):
    """name 없이 부르면 기본 모델 정보(예전과 같은 칸) + models(모든 모델 정보)."""
    with _lock:
        if name is not None and name != MODEL_NAME:
            return _info_of(name, _models.get(name, _empty()))
        out = _info_of(MODEL_NAME, _state)
        out["models"] = {n: _info_of(n, st) for n, st in _models.items()}
        return out


def is_loaded(name=None):
    with _lock:
        st = _models.get(name or MODEL_NAME)
        return st is not None and st["model"] is not None
