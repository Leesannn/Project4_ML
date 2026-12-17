"""Retrain the two selected Bosch configurations from the original CSV files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

BATCH = 8192
HERE = Path(__file__).resolve().parent
ESTIMATORS = {
    "histgb": HistGradientBoostingClassifier,
    "random_forest": RandomForestClassifier,
}


def column_names(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return next(csv.reader(stream))


def date_order(path):
    columns = column_names(path)
    if columns[0] != "Id" or len(columns) < 2:
        raise ValueError("The date CSV must start with Id and contain date columns.")
    column_types = dict.fromkeys(columns, np.float64)
    column_types["Id"] = np.int32
    id_chunks = []
    time_chunks = []
    for chunk in pd.read_csv(path, dtype=column_types, chunksize=BATCH):
        id_chunks.append(chunk["Id"].to_numpy(copy=True))
        time_chunks.append(np.fmax.reduce(chunk.iloc[:, 1:].to_numpy(copy=False), axis=1))
    ids = np.concatenate(id_chunks)
    times = np.concatenate(time_chunks)
    positions_by_id = pd.Index(ids)
    if not positions_by_id.is_unique:
        raise ValueError("Duplicate Id in the date CSV.")
    present = np.flatnonzero(np.isfinite(times))
    ordered = present[np.lexsort((ids[present], times[present]))]
    if len(ordered) < 5:
        raise ValueError("At least five rows with usable dates are required.")
    positions = np.full(len(ids), -1, dtype=np.int64)
    positions[ordered] = np.arange(len(ordered))
    return positions_by_id, ordered, times, positions


def load_numeric(path, features, date_index, ordered, positions, cache):
    if column_names(path) != ["Id", *features, "Response"]:
        raise ValueError("The numeric CSV column order differs from the saved feature schema.")
    data = np.lib.format.open_memmap(cache, mode="w+", dtype=np.float32,
                                   shape=(len(ordered), len(features)))
    labels = np.empty(len(ordered), dtype=np.int8)
    seen = np.zeros(len(date_index), dtype=bool)
    missing_time_defects = 0
    column_types = dict.fromkeys(features, np.float32)
    column_types.update(Id=np.int32, Response=np.int8)
    try:
        for chunk in pd.read_csv(path, dtype=column_types, chunksize=BATCH):
            indices = date_index.get_indexer(chunk["Id"])
            if (indices < 0).any() or len(np.unique(indices)) != len(indices) or seen[indices].any():
                raise ValueError("The numeric CSV contains a duplicate Id or an Id missing from the date CSV.")
            seen[indices] = True
            response = chunk["Response"].to_numpy(copy=False)
            if not np.isin(response, [0, 1]).all():
                raise ValueError("Response must be either 0 or 1.")
            destination = positions[indices]
            keep = destination >= 0
            missing_time_defects += int(response[~keep].sum())
            data[destination[keep]] = chunk[features].to_numpy(dtype=np.float32, copy=False)[keep]
            labels[destination[keep]] = response[keep]
        if not seen.all():
            raise ValueError("Some Ids from the date CSV were missing from the numeric CSV.")
        data.flush()
    except BaseException:
        data._mmap.close()
        raise
    return data, labels, missing_time_defects


def make_splits(date_index, ordered, times, labels, missing_time_defects):
    size = len(ordered)
    bounds = (0, size * 3 // 5, size * 4 // 5, size)
    result = {}
    for name, start, stop in zip(("Train", "Validation", "Test"), bounds, bounds[1:]):
        source_rows = ordered[start:stop]
        result[name] = {
            "start": start,
            "stop": stop,
            "count": stop - start,
            "positive": int(labels[start:stop].sum()),
            "first": float(times[source_rows[0]]),
            "last": float(times[source_rows[-1]]),
            "ids_sha256": hashlib.sha256(date_index.to_numpy()[source_rows].tobytes()).hexdigest(),
        }
    return {"input_rows": len(date_index), "valid_time_rows": size,
            "missing_time_rows": len(date_index) - size,
            "missing_time_positive": missing_time_defects, "splits": result}


def fit_fill(train):
    minimum = np.full(train.shape[1], np.inf, dtype=np.float32)
    for pos in range(0, len(train), BATCH):
        minimum = np.fmin(minimum, np.fmin.reduce(train[pos:pos+BATCH], axis=0))
    return np.where(np.isfinite(minimum), minimum - 1, -1)


def fit_model(key, parameters, train, labels, fill, cache):
    params = dict(parameters)
    if isinstance(params.get("class_weight"), dict):
        params["class_weight"] = {int(label): value for label, value in params["class_weight"].items()}
    model = ESTIMATORS[key](**params)
    if key == "histgb":
        return model.fit(train, labels)
    filled = np.lib.format.open_memmap(cache, mode="w+", dtype=np.float32, shape=train.shape)
    try:
        for pos in range(0, len(train), BATCH):
            block = train[pos:pos+BATCH]
            filled[pos:pos+len(block)] = np.where(np.isnan(block), fill, block)
        filled.flush()
        model.fit(filled, labels)
    finally:
        # Windows requires the mapping to be released before its file is removed.
        filled._mmap.close()
    return model


def evaluate(model, features, labels, fill, threshold):
    class_index = list(model.classes_).index(1)
    tp = fp = 0
    for pos in range(0, len(features), BATCH):
        block = features[pos:pos+BATCH]
        if fill is not None:
            block = np.where(np.isnan(block), fill, block)
        predicted = model.predict_proba(block)[:, class_index] >= threshold
        actual = labels[pos:pos+len(block)] == 1
        tp += int(np.count_nonzero(predicted & actual))
        fp += int(np.count_nonzero(predicted & ~actual))
    positive = int(np.count_nonzero(labels == 1))
    fn = positive - tp
    tn = len(labels) - positive - fp
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "recall": tp / positive if positive else None}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numeric", type=Path, required=True)
    parser.add_argument("--dates", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=[*ESTIMATORS, "both"], default="both")
    args = parser.parse_args()

    configs = json.loads((HERE / "selected_configs.json").read_text(encoding="utf-8"))
    schema = json.loads((HERE.parent / "schema" / "feature_columns.json").read_text(encoding="utf-8"))
    keys = list(ESTIMATORS) if args.model == "both" else [args.model]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    idx, ordered, times, positions = date_order(args.dates)
    with TemporaryDirectory(dir=args.output_dir, prefix="working-") as temp:
        cache = Path(temp)
        matrix, labels, excluded_defects = load_numeric(args.numeric, schema["columns"],
                                                        idx, ordered, positions, cache / "sorted.npy")
        try:
            split_info = make_splits(idx, ordered, times, labels, excluded_defects)
            splits = split_info["splits"]
            train_end = splits["Train"]["stop"]
            if len(np.unique(labels[:train_end])) != 2:
                raise ValueError("The Train split must contain both normal and defective labels.")
            save_json(args.output_dir / "split.json", split_info)
            fill = fit_fill(matrix[:train_end]) if "random_forest" in keys else None
            if fill is not None:
                np.save(args.output_dir / "fill.npy", fill)
            scores = {}
            for key in keys:
                model = fit_model(key, configs["models"][key]["estimator_params"], matrix[:train_end],
                                  labels[:train_end], fill, cache / "filled_train.npy")
                joblib.dump(model, args.output_dir / f"{key}_retrained.joblib")
                used_fill = fill if key == "random_forest" else None
                scores[key] = {}
                for phase in ("Validation", "Test"):
                    rows = slice(splits[phase]["start"], splits[phase]["stop"])
                    scores[key][phase] = evaluate(model, matrix[rows], labels[rows], used_fill, configs["threshold"])
        finally:
            matrix._mmap.close()
    save_json(args.output_dir / "metrics.json", scores)
    print(args.output_dir / "metrics.json")


if __name__ == "__main__":
    main()

