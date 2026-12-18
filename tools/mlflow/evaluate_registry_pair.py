"""Compare the full-process MLflow aliases on Bosch's locked chronological Test split."""

import argparse
import hashlib
import json
import os
import sys
from contextlib import redirect_stdout
from importlib import import_module
from pathlib import Path

import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient

MODEL_NAME = "bosch-f1-tuning"
ROLES = ("champion", "challenger")
HANDOFF = Path(__file__).resolve().parents[2] / "results" / "top_two" / "histgb-10-rf-09-handoff"
FEATURE_SCHEMA = HANDOFF / "schema" / "feature_columns.json"
LOCKED_SPLIT = HANDOFF / "training" / "original_split.json"
# The handoff directory contains the original split and scoring code used by training.
training = import_module("results.top_two.histgb-10-rf-09-handoff.training.retrain_selected")


def resolve_pair() -> dict:
    """Resolve each alias once, before the potentially long CSV scan."""
    client = MlflowClient()
    models = {}
    for role in ROLES:
        version = client.get_model_version_by_alias(MODEL_NAME, role)
        if version.status != "READY" or not version.run_id:
            raise ValueError(f"{MODEL_NAME}@{role} must refer to a READY version with a Tracking Run.")
        run = client.get_run(version.run_id)
        if (version.tags.get("input_schema") != "full_process_numeric_968"
                or run.data.params.get("positive_label") != "1"
                or run.data.tags.get("evaluation_protocol") != "chronological_60_20_20_threshold_0.5"):
            raise ValueError(f"{MODEL_NAME} version {version.version} does not declare the locked Bosch evaluation contract.")
        threshold = float(run.data.params["classification_threshold"])
        if threshold != 0.5 or float(version.tags["evaluation_threshold"]) != threshold:
            raise ValueError(f"{MODEL_NAME} version {version.version} must declare the locked threshold of 0.5.")
        models[role] = {
            "registered_model": version.name,
            "version": str(version.version),
            "mlflow_run_id": version.run_id,
            "uri": f"models:/{version.name}/{version.version}",
            "threshold": threshold,
            "estimator": run.data.params["model"],
            "missing_value_policy": run.data.params["missing_value_handling"],
        }
    if models["champion"]["version"] == models["challenger"]["version"]:
        raise ValueError("Champion and Challenger must resolve to different versions.")
    return models


def evaluate_pair(numeric: Path, dates: Path, pair: dict) -> dict:
    """Score both frozen models on the same chunks and preserve the Test cohort identity."""
    features = json.loads(FEATURE_SCHEMA.read_text(encoding="utf-8"))["columns"]
    locked = json.loads(LOCKED_SPLIT.read_text(encoding="utf-8"))
    test = locked["splits"]["Test"]
    if training.column_names(numeric) != ["Id", *features, "Response"]:
        raise ValueError("The numeric CSV does not match the full-process feature order.")
    model_by_role = {role: mlflow.sklearn.load_model(pair[role]["uri"]) for role in ROLES}
    for role, model in model_by_role.items():
        if model.n_features_in_ != len(features) or set(model.classes_) != {0, 1}:
            raise ValueError(f"The {role} model has an incompatible feature count or class labels.")

    date_ids, ordered, _, _ = training.date_order(dates)
    if (len(date_ids), len(ordered)) != (locked["input_rows"], locked["valid_time_rows"]):
        raise ValueError("The date CSV row counts differ from the locked Bosch split.")
    cohort = date_ids.take(ordered[test["start"]:test["stop"]])
    ids_hash = hashlib.sha256(cohort.to_numpy().astype("<i4", copy=False).tobytes()).hexdigest()
    if ids_hash != test["ids_sha256"]:
        raise ValueError("The chronologically ordered Test IDs differ from the locked Bosch split.")

    # Keep only one CSV chunk in memory. The stored sklearn models apply their own preprocessing.
    types = dict.fromkeys(features, np.float32)
    types.update(Id=np.int64, Response=np.int64)
    seen = np.zeros(len(cohort), dtype=bool)
    totals = {role: dict.fromkeys(("tp", "fp", "fn", "tn"), 0) for role in ROLES}
    fingerprints = {field: hashlib.sha256() for field in ("ids", "features", "labels")}
    positives = rows = 0
    for chunk in pd.read_csv(numeric, dtype=types, chunksize=training.BATCH):
        rows += len(chunk)
        positions = cohort.get_indexer(chunk["Id"])
        selected = positions >= 0
        if not selected.any():
            continue
        positions = positions[selected]
        if len(np.unique(positions)) != len(positions) or seen[positions].any():
            raise ValueError("The numeric CSV repeats an ID in the locked Test split.")
        seen[positions] = True
        records = chunk.loc[selected]
        labels = records["Response"].to_numpy()
        values = records[features].to_numpy(dtype=np.float32, copy=False)
        if not np.isin(labels, [0, 1]).all() or np.isinf(values).any():
            raise ValueError("Test rows must have binary Response values and finite or missing measurements.")
        positives += int(labels.sum())
        fingerprints["ids"].update(records["Id"].to_numpy(dtype="<i4").tobytes())
        fingerprints["features"].update(values.astype("<f4", copy=False).tobytes())
        fingerprints["labels"].update(labels.astype(np.uint8, copy=False).tobytes())
        for role in ROLES:
            batch_result = training.evaluate(model_by_role[role], values, labels, None, pair[role]["threshold"])
            for metric in totals[role]:
                totals[role][metric] += batch_result[metric]

    if rows != locked["input_rows"] or not seen.all() or positives != test["positive"]:
        raise ValueError("The numeric CSV does not match the locked Test row and positive counts.")
    metrics = {}
    for role, counts in totals.items():
        tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
        metrics[role] = {**counts, "f1": 2 * tp / (2 * tp + fp + fn), "recall": tp / (tp + fn),
                         "false_positive_rate": fp / (fp + tn)}
    return {
        "models": pair,
        "data": {
            "split": "chronological_60_20_20_test",
            "parts": len(cohort), "positive_parts": positives, "feature_count": len(features),
            "chronological_ids_sha256": ids_hash,
            "feature_schema_sha256": hashlib.sha256(FEATURE_SCHEMA.read_bytes()).hexdigest(),
            "csv_order_sha256": {field: digest.hexdigest() for field, digest in fingerprints.items()},
        },
        "metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("resolve")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--numeric", type=Path, required=True)
    evaluate.add_argument("--dates", type=Path, required=True)
    evaluate.add_argument("--pair-json", type=json.loads, required=True)
    args = parser.parse_args()
    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    # Artifact download progress goes to stderr so the DAG can parse a single JSON result.
    with redirect_stdout(sys.stderr):
        result = resolve_pair() if args.command == "resolve" else evaluate_pair(args.numeric, args.dates, args.pair_json)
    print(json.dumps(result, allow_nan=False))
