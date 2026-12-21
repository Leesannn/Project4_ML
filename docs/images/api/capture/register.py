"""캡처용 로컬 MLflow에 실제 모델 두 개 등록 (팀 레포 결과 파일 그대로)."""
import os, sys, joblib
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow
from mlflow import MlflowClient
repo = sys.argv[1]
items = [("bosch-l3-risk", f"{repo}/results/top_two/pre-l3-histgb-05-rf-03/models/hist-5.joblib", "0.100595"),
         ("bosch-l3-mid-risk", f"{repo}/results/top_two/l3-mid-histgb-05-rf-03/models/histgb-l3-mid.joblib", "0.093341")]
c = MlflowClient()
for name, path, thr in items:
    model = joblib.load(path)
    from skops.io import get_untrusted_types, dumps
    trusted = get_untrusted_types(data=dumps(model))
    with mlflow.start_run(run_name=name):
        mlflow.sklearn.log_model(model, name="model", registered_model_name=name, skops_trusted_types=trusted)
    v = max(int(x.version) for x in c.search_model_versions(f"name='{name}'"))
    c.set_registered_model_alias(name, "champion", str(v))
    c.set_model_version_tag(name, str(v), "recheck_threshold", thr)
    print("registered", name, "v", v, "trusted", trusted)
