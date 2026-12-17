"""Verify output from the selected Bosch trainers using their Python environment."""

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np

SPLITS = ("Train", "Validation", "Test")


def verify_splits(report: dict) -> dict:
    splits = report["splits"]
    next_start = 0
    for name in SPLITS:
        split = splits[name]
        count = split["count"]
        if (
            type(count) is not int or count <= 0
            or type(split["positive"]) is not int or not 0 <= split["positive"] <= count
            or split["start"] != next_start or split["stop"] != next_start + count
        ):
            raise ValueError(f"Invalid split boundaries or row counts: {name}")
        next_start = split["stop"]
    if next_start != report["valid_time_rows"]:
        raise ValueError("Split row counts do not match the number of rows with usable dates.")
    return splits


def verify_metrics(metrics: dict, split: dict, label: str) -> None:
    counts = [metrics[key] for key in ("tp", "fp", "fn", "tn")]
    if any(type(value) is not int or value < 0 for value in counts):
        raise ValueError(f"Confusion counts must be non-negative integers: {label}")
    tp, fp, fn, _ = counts
    if sum(counts) != split["count"] or tp + fn != split["positive"]:
        raise ValueError(f"Confusion counts do not match the split: {label}")
    f1_denominator = 2 * tp + fp + fn
    expected = {
        "f1": 2 * tp / f1_denominator if f1_denominator else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }
    for metric, agreed in expected.items():
        value = metrics[metric]
        if agreed is None and value is None:
            continue
        if agreed is None or type(value) not in (float, int) or not math.isclose(value, agreed):
            raise ValueError(f"{metric} does not match the confusion counts: {label}")


def verify_output(output_dir: Path, feature_count: int, models: list[str]) -> dict:
    files = ["metrics.json", "split.json"]
    splits = verify_splits(json.loads((output_dir / "split.json").read_text(encoding="utf-8")))
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    if set(metrics) != set(models):
        raise ValueError("The metrics must cover exactly the requested models.")

    for name in models:
        model_file = f"{name}_retrained.joblib"
        model = joblib.load(output_dir / model_file)
        if model.n_features_in_ != feature_count or list(model.classes_) != [0, 1]:
            raise ValueError(f"Invalid feature count or class labels: {model_file}")
        files.append(model_file)
        if set(metrics[name]) != {"Validation", "Test"}:
            raise ValueError(f"Expected Validation and Test metrics for {name}.")
        for phase in ("Validation", "Test"):
            verify_metrics(metrics[name][phase], splits[phase], f"{name}/{phase}")

    if "random_forest" in models:
        fill = np.load(output_dir / "fill.npy", allow_pickle=False)
        if fill.shape != (feature_count,) or not np.isfinite(fill).all():
            raise ValueError("fill.npy must contain one finite replacement value per feature.")
        files.append("fill.npy")

    return {"files": files, "split_counts": {name: splits[name]["count"] for name in SPLITS}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("feature_count", type=int)
    parser.add_argument("models", nargs="+", choices=("histgb", "random_forest"))
    args = parser.parse_args()
    print(json.dumps(verify_output(args.output_dir, args.feature_count, args.models)))
