"""Evaluate the shared Bosch Registry pair and record promotion eligibility."""

import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from airflow.sdk import Param, dag, get_current_context, task

REPO_ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger(__name__)


def run_evaluator(command: str, *args: str) -> dict:
    default_python = Path.home() / ".venvs" / "bosch-mlflow" / "bin" / "python"
    python = Path(os.environ.get("BOSCH_MLFLOW_PYTHON", default_python)).expanduser()
    if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"Set BOSCH_MLFLOW_PYTHON to an executable Python path: {python}")
    if not os.getenv("MLFLOW_TRACKING_URI", "").startswith(("http://", "https://")):
        raise ValueError("Set MLFLOW_TRACKING_URI to the shared HTTP(S) MLflow server.")
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    env["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"
    result = subprocess.run(
        [str(python), "-m", "tools.mlflow.evaluate_registry_pair", command, *args],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"MLflow evaluation step {command!r} failed:\n{result.stderr[-5000:]}")
    return json.loads(result.stdout)


def promotion_result(metrics: dict, policy: dict) -> dict:
    champion, challenger = metrics["champion"], metrics["challenger"]
    deltas = {name: challenger[name] - champion[name] for name in ("f1", "recall", "fp")}
    checks = {
        "f1_improves": deltas["f1"] > 0 and deltas["f1"] >= policy["min_f1_gain"],
        "recall_within_limit": deltas["recall"] >= -policy["max_recall_drop"],
        "false_positives_within_limit": deltas["fp"] <= policy["max_extra_false_positives"],
    }
    return {"eligible": all(checks.values()), "criteria": checks, "challenger_minus_champion": deltas}


@dag(
    dag_id="bosch_model_evaluation",
    description="Compare the shared MLflow Champion and Challenger on the locked Bosch Test split.",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["bosch", "mlflow", "evaluation"],
    params={
        "numeric_csv": Param(type="string", minLength=1, description="Absolute path to the original train_numeric.csv."),
        "date_csv": Param(type="string", minLength=1, description="Absolute path to the original train_date.csv."),
        "min_f1_gain": Param(0.0, type="number", minimum=0, maximum=1,
                             description="Minimum absolute F1 gain. A tie never qualifies."),
        "max_recall_drop": Param(0.0, type="number", minimum=0, maximum=1,
                                 description="Maximum absolute recall decrease, as a fraction."),
        "max_extra_false_positives": Param(0, type="integer", minimum=0,
                                          description="Maximum extra false-positive parts."),
    },
)
def bosch_model_evaluation():
    @task(retries=0, multiple_outputs=False)
    def resolve_model_pair() -> dict:
        params = get_current_context()["params"]
        inputs = {}
        for name in ("numeric_csv", "date_csv"):
            path = Path(params[name]).expanduser()
            if not path.is_absolute() or not path.is_file():
                raise ValueError(f"{name} must be an absolute path to a readable CSV.")
            inputs[name] = str(path.resolve())
        if inputs["numeric_csv"] == inputs["date_csv"]:
            raise ValueError("Use separate numeric and date CSVs.")
        models = run_evaluator("resolve")
        LOG.info("Resolved Registry versions for this evaluation: %s", models)
        return {**inputs, "models": models}

    @task(retries=0, multiple_outputs=False)
    def evaluate_same_test(resolved: dict) -> dict:
        result = run_evaluator("evaluate", "--numeric", resolved["numeric_csv"], "--dates", resolved["date_csv"],
                               "--pair-json", json.dumps(resolved["models"]))
        LOG.info("Evaluated %s parts: %s", result["data"]["parts"], result["metrics"])
        return result

    @task(retries=0, multiple_outputs=False)
    def check_promotion_criteria(evaluation: dict) -> dict:
        context = get_current_context()
        run_id = context["ti"].run_id
        policy = {key: context["params"][key] for key in ("min_f1_gain", "max_recall_drop", "max_extra_false_positives")}
        report = {"airflow_run_id": run_id, **evaluation, "policy": policy,
                  **promotion_result(evaluation["metrics"], policy)}
        home = Path(os.getenv("AIRFLOW_HOME", Path.home() / "airflow")).expanduser().resolve()
        run_key = hashlib.sha256(run_id.encode()).hexdigest()[:20]
        directory = home / "bosch-model-evaluation" / run_key
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "promotion-evaluation.json"
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete_on_close=False) as staged:
            json.dump(report, staged, indent=2, allow_nan=False)
            staged.write("\n")
            staged.close()
            Path(staged.name).replace(path)
        LOG.info("Promotion eligibility=%s criteria=%s report=%s", report["eligible"], report["criteria"], path)
        return {**report, "report_path": str(path)}

    check_promotion_criteria(evaluate_same_test(resolve_model_pair()))


model_evaluation_dag = bosch_model_evaluation()
