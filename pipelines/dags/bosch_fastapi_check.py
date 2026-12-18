"""Check the deployed Bosch prediction API from the Airflow worker."""

import logging
from datetime import timedelta

import httpx
from airflow.sdk import BaseHook, Param, dag, get_current_context, task
from airflow.sdk.exceptions import AirflowSkipException

CONNECTION_ID = "bosch_serving_api"
LOG = logging.getLogger(__name__)


def call_api(path: str, payload: dict | None = None) -> dict:
    connection = BaseHook.get_connection(CONNECTION_ID)
    scheme = connection.schema or "http"
    if scheme not in {"http", "https"} or not connection.host:
        raise ValueError(f"Set the HTTP(S) scheme and host on Airflow Connection {CONNECTION_ID}.")

    method = "GET" if payload is None else "POST"
    try:
        base_url = httpx.URL(scheme=scheme, host=connection.host, port=connection.port)
        with httpx.Client(base_url=base_url, timeout=10) as client:
            response = client.request(method, path, json=payload)
    except httpx.RequestError as error:
        raise RuntimeError(f"{method} {path} could not reach FastAPI ({type(error).__name__}).") from error

    if response.status_code != 200:
        raise RuntimeError(f"{method} {path} returned HTTP {response.status_code}; expected 200.")
    try:
        body = response.json()
    except ValueError as error:
        raise RuntimeError(f"{method} {path} returned invalid JSON.") from error
    if not isinstance(body, dict):
        raise RuntimeError(f"{method} {path} must return a JSON object.")
    return body


def model_identity(body: dict, source: str) -> dict:
    name, version, run_id = (body.get(field) for field in ("model", "version", "run_id"))
    if (
        not isinstance(name, str) or not name.strip()
        or type(version) is not int or version <= 0
        or not isinstance(run_id, str) or not run_id.strip()
    ):
        raise RuntimeError(f"{source} must identify a loaded model with a version and an MLflow Run ID.")
    return {"model": name, "version": version, "run_id": run_id}


def is_probability(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1


@dag(
    dag_id="bosch_fastapi_check",
    description="Check FastAPI readiness, loaded model metadata, and an optional test prediction.",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["bosch", "serving"],
    params={
        "prediction_request": Param(
            None, type=["null", "object"], required=["part_id", "checkpoint", "cutoff", "records"],
            description="Optional synthetic /predict request. Use an endpoint with alerts disabled.",
        ),
        "prediction_model": Param(
            None, type=["null", "string"], minLength=1,
            description="Registry model name for the test checkpoint. Defaults to the API's default model.",
        ),
    },
)
def bosch_fastapi_check():
    @task(retries=1, retry_delay=timedelta(seconds=10), multiple_outputs=False)
    def check_health() -> dict:
        body = call_api("/health")
        if body.get("status") != "ok":
            raise RuntimeError("GET /health must report status=ok.")
        summary = model_identity(body, "/health")
        LOG.info("FastAPI is ready with model %s version %s", summary["model"], summary["version"])
        return summary

    @task(retries=0, multiple_outputs=False)
    def check_model(health: dict) -> dict:
        body = call_api("/model")
        primary = model_identity(body, "/model")
        # /health describes the default model even when /predict routes to a different one.
        if primary != health:
            raise RuntimeError("/health and /model returned different default model metadata; check for a reload.")

        params = get_current_context()["params"]
        selected = primary
        model_info = body
        name = params["prediction_model"]
        if params["prediction_request"] is not None and name and name != primary["model"]:
            models = body.get("models")
            model_info = models.get(name) if isinstance(models, dict) else None
            if not isinstance(model_info, dict) or model_info.get("model") != name:
                raise RuntimeError(f"GET /model did not list the test model {name!r}.")
            selected = model_identity(model_info, f"/model entry for {name!r}")
        LOG.info("FastAPI model metadata %s", selected)
        return {**selected, "threshold": model_info.get("threshold")}

    @task(retries=0, multiple_outputs=False)
    def check_prediction(model: dict) -> dict:
        payload = get_current_context()["params"]["prediction_request"]
        if payload is None:
            raise AirflowSkipException("No test request supplied. Only readiness and model metadata were checked.")
        if not is_probability(model["threshold"]):
            raise RuntimeError("The test model needs a recheck threshold between 0 and 1 to return a scored decision.")

        # POST can write serving logs and send alerts, so it is opt-in and never retried automatically.
        body = call_api("/predict", payload)
        if body.get("part_id") != str(payload["part_id"]) or body.get("checkpoint") != payload["checkpoint"]:
            raise RuntimeError("POST /predict returned a different part ID or checkpoint.")
        if type(body.get("model_version")) is not int or body["model_version"] != model["version"]:
            raise RuntimeError("POST /predict used a different model version than GET /model reported for the test.")
        if body.get("decision") == "HOLD":
            raise RuntimeError("POST /predict returned HOLD. Check the test inputs and serving logs.")

        score, threshold = body.get("score"), body.get("threshold")
        if not is_probability(score) or not is_probability(threshold) or threshold != model["threshold"]:
            raise RuntimeError("POST /predict did not return a valid score and the loaded model's threshold.")
        decision = "RECHECK" if score >= threshold else "PASS"
        if body.get("decision") != decision:
            raise RuntimeError(f"POST /predict must report {decision} for its score and threshold.")

        summary = {**model, "checkpoint": body["checkpoint"], "score": score, "decision": decision}
        LOG.info("FastAPI prediction contract passed %s", summary)
        return summary

    check_prediction(check_model(check_health()))


fastapi_check_dag = bosch_fastapi_check()
