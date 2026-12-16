"""가짜 모델을 모델 창고에 등록한다. 진짜 champion(JY, 수요일)이 오기 전에 /reload·롤백·재학습을 시험하는 용도. 담당: 김형준.

    python -m pipelines.fake_models setup            # 버전 1·2 등록, champion=2, previous=1
    python -m pipelines.fake_models retrain 0.09     # 새 버전 하나 등록하고 마지막 줄에 {"version": N} (RETRAIN_CMD 시험용)

가짜 모델은 입력 3열(f0, f1, f2)에 대한 로지스틱 회귀이고, val_recall_at_5 태그로 검증 점수를 흉내 낸다.
"""
import json
import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow
import numpy as np
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression

MODEL_NAME = os.getenv("MODEL_NAME", "bosch-l3-risk")


def register(seed, score):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(200, 3))
    y = (x[:, 0] + rng.normal(scale=0.5, size=200) > 1.5).astype(int)
    model = LogisticRegression(random_state=seed).fit(x, y)
    mlflow.set_experiment("bosch-fake-models")
    with mlflow.start_run(run_name=f"fake-{seed}"):
        mlflow.log_metric("val_recall_at_5", score)
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME, input_example=x[:2])
    version = int(info.registered_model_version)
    MlflowClient().set_model_version_tag(MODEL_NAME, str(version), "val_recall_at_5", str(score))
    MlflowClient().set_model_version_tag(MODEL_NAME, str(version), "fake", "true")
    return version


def setup():
    v1, v2 = register(1, 0.060), register(2, 0.065)
    c = MlflowClient()
    c.set_registered_model_alias(MODEL_NAME, "previous", str(v1))
    c.set_registered_model_alias(MODEL_NAME, "champion", str(v2))
    return {"previous": v1, "champion": v2}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "setup"
    if cmd == "setup":
        print(json.dumps(setup()))
    elif cmd == "retrain":
        score = float(sys.argv[2]) if len(sys.argv) > 2 else 0.07
        print(json.dumps({"version": register(int(score * 10000), score)}))
    else:
        raise SystemExit(f"알 수 없는 명령: {cmd}")
