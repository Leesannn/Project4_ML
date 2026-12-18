"""Fit the pre-L3 Random Forest #03 settings with native NaN handling."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score


PARAMETERS = {
    "class_weight": {0: 1, 1: 18},
    "max_depth": 13,
    "min_samples_leaf": 17,
    "max_features": 40,
    "n_estimators": 80,
    "random_state": 42,
}
THRESHOLD = 0.5
FEATURE_COUNT = 723
MODEL_FILENAME = "random-forest-pre-l3-nan.joblib"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_split(split, expected):
    if split["splits"] != expected["splits"] or split["feature_count"] != expected["feature_count"]:
        raise ValueError("The prepared data does not reproduce the original pre-L3 split and feature count.")


def evaluate(model, matrix, labels):
    scores = np.empty(len(labels), dtype=np.float64)
    positive_index = list(model.classes_).index(1)
    batch_size = 8192
    for start in range(0, len(labels), batch_size):
        stop = min(start + batch_size, len(labels))
        scores[start:stop] = model.predict_proba(matrix[start:stop])[:, positive_index]

    predictions = scores >= THRESHOLD
    positive = labels == 1
    tp = int(np.count_nonzero(predictions & positive))
    fp = int(np.count_nonzero(predictions & ~positive))
    fn = int(np.count_nonzero(~predictions & positive))
    tn = len(labels) - tp - fp - fn
    return {
        "rows": len(labels), "positive": tp + fn, "predicted_positive": tp + fp,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "average_precision": float(average_precision_score(positive, scores)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True, help="Directory produced by pre-L3 prepare.py")
    parser.add_argument("--numeric", type=Path, required=True, help="Original train_numeric.csv, read for column order")
    parser.add_argument("--expected-split", type=Path, help="Original pre-L3 split.json for ID-hash verification")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4, help="Number of workers, adjustable to available memory")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / MODEL_FILENAME
    if model_path.exists():
        raise FileExistsError(f"Use a new output folder. A model already exists at {model_path}.")

    split = read_json(args.prepared / "split.json")
    if args.expected_split:
        verify_split(split, read_json(args.expected_split))
        print("Verified original pre-L3 split sizes, times, and part ID hashes.", flush=True)
    with args.numeric.open(encoding="utf-8", newline="") as handle:
        columns = [name for name in next(csv.reader(handle)) if name.startswith(("L0_", "L1_", "L2_"))]
    # The native NaN scanner needs a writable buffer. Copy-on-write preserves the prepared file.
    matrix = np.load(args.prepared / "sorted_numeric.npy", mmap_mode="c", allow_pickle=False)
    labels = np.load(args.prepared / "response.npy", mmap_mode="r", allow_pickle=False)
    if len(columns) != FEATURE_COUNT or matrix.shape != (len(labels), FEATURE_COUNT):
        raise ValueError("Expected a prepared matrix with 723 L0-L2 features and a label per row.")

    ranges = {name: slice(info["start"], info["stop"]) for name, info in split["splits"].items()}
    train = ranges["Train"]
    model = RandomForestClassifier(**PARAMETERS, n_jobs=args.jobs, verbose=2)
    start_time = perf_counter()
    print(f"Training {PARAMETERS['n_estimators']} trees on {train.stop - train.start:,} parts with native NaNs.", flush=True)
    model.fit(matrix[train], labels[train])
    fit_seconds = perf_counter() - start_time
    model.set_params(verbose=0)
    print(f"Training completed in {fit_seconds:.1f} seconds. Evaluating Validation, then Test.", flush=True)

    metrics = {name: evaluate(model, matrix[ranges[name]], labels[ranges[name]]) for name in ("Validation", "Test")}
    pending = model_path.with_suffix(".tmp")
    joblib.dump(model, pending, compress=3)
    restored = joblib.load(pending)
    sample = matrix[ranges["Validation"]][:32]
    np.testing.assert_allclose(restored.predict_proba(sample), model.predict_proba(sample), rtol=0, atol=1e-13)
    with pending.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()

    write_json(args.output / "config.json", {
        "model": "RandomForestClassifier", "checkpoint": "l3_entry", "feature_count": FEATURE_COUNT,
        "missing_value_policy": "native_nan", "threshold": THRESHOLD, "hyperparameters": model.get_params(),
        "source_configuration": "pre-L3 Random Forest #03 with a fixed random seed",
        "versions": {"scikit_learn": sklearn.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
    })
    write_json(args.output / "feature_columns.json", {"checkpoint": "l3_entry", "columns": columns})
    write_json(args.output / "split.json", split)
    write_json(args.output / "metrics.json", {
        "threshold": THRESHOLD, "fit_seconds": fit_seconds,
        "artifact": {"filename": MODEL_FILENAME, "sha256": digest}, "metrics": metrics,
    })
    pending.replace(model_path)
    for name, result in metrics.items():
        print(f"{name}: F1={result['f1']:.6f}, AP={result['average_precision']:.6f}, "
              f"TP={result['tp']}, FP={result['fp']}, FN={result['fn']}, TN={result['tn']}", flush=True)


if __name__ == "__main__":
    main()
