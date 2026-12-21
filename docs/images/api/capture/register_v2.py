import os, sys, joblib
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow
from mlflow import MlflowClient
from skops.io import get_untrusted_types, dumps
m = joblib.load(sys.argv[1] + "/results/top_two/pre-l3-rf-nan/models/random-forest-pre-l3-nan.joblib")
with mlflow.start_run(run_name="bosch-l3-risk-rf-nan"):
    mlflow.sklearn.log_model(m, name="model", registered_model_name="bosch-l3-risk", skops_trusted_types=get_untrusted_types(data=dumps(m)))
c = MlflowClient(); v = max(int(x.version) for x in c.search_model_versions("name='bosch-l3-risk'"))
c.set_model_version_tag("bosch-l3-risk", str(v), "recheck_threshold", "0.133675"); print("v", v)
