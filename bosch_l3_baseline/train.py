"""Train and evaluate two scikit-learn baselines from the original Bosch CSVs."""

import argparse
import csv
import json
import math
import platform
import re
from importlib.metadata import version
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from threadpoolctl import threadpool_limits


HOLDOUT_START = 135656  # Bosch time in hundredths
VALIDATION_FRACTION = 0.20
INSPECTION_PERCENT = 5
MAX_ROUNDS = 800
PATIENCE = 50
SEED = 42
CHUNK_ROWS = 16_384
FEATURE_PATTERN = re.compile(r"(L[0-3]_S\d+)_[DF]\d+")
CANDIDATES = [
    {"max_depth": 4, "max_leaf_nodes": 15, "min_samples_leaf": 200},
    {"max_depth": 6, "max_leaf_nodes": 31, "min_samples_leaf": 100},
    {"max_depth": 8, "max_leaf_nodes": 63, "min_samples_leaf": 100},
]
FIXED_PARAMS = {
    "loss": "log_loss",
    "scoring": "average_precision",
    "learning_rate": 0.05,
    "max_bins": 63,
    "l2_regularization": 0.0,
    "max_features": 1.0,
    "categorical_features": None,
    "class_weight": None,
    "random_state": SEED,
    "validation_fraction": None,
    "n_iter_no_change": PATIENCE,
    "tol": 0.0,
}


def original_csv(root, name):
    for path in (root / name, root / name / name):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Expected {name} in {root} or {root / name}")


def group_columns(path, suffix):
    with path.open(encoding="ascii", newline="") as handle:
        columns = next(csv.reader(handle))
    groups = {}
    for column in columns:
        if column in {"Id", "Response"}:
            continue
        match = FEATURE_PATTERN.fullmatch(column)
        if not match or column.split("_")[-1][0] != suffix:
            raise ValueError(f"Unexpected feature name in {path.name}: {column}")
        groups.setdefault(match[1], []).append(column)
    return groups


def read_chunks(path, columns, float_type):
    dtypes = dict.fromkeys(columns, float_type)
    dtypes["Id"] = "int64"
    if "Response" in columns:
        dtypes["Response"] = "int8"
    return pd.read_csv(path, usecols=columns, dtype=dtypes, chunksize=CHUNK_ROWS)


def part_counts(labels):
    return {"rows": int(labels.size), "defects": int(labels.sum(dtype=np.int64))}


def extract_features(root):
    date_path = original_csv(root, "train_date.csv")
    numeric_path = original_csv(root, "train_numeric.csv")
    date_groups = group_columns(date_path, "D")
    numeric_groups = {
        station: columns for station, columns in group_columns(numeric_path, "F").items()
        if not station.startswith("L3_")
    }
    upstream = [station for station in date_groups if not station.startswith("L3_")]
    if numeric_groups.keys() - date_groups.keys():
        raise ValueError("An upstream numeric station has no date columns")
    date_columns = [column for columns in date_groups.values() for column in columns]
    l3_columns = [
        column for station, columns in date_groups.items() if station.startswith("L3_")
        for column in columns
    ]
    numeric_columns = [column for station in upstream for column in numeric_groups.get(station, [])]
    process_names = [
        f"{station}_{stat}" for station in upstream
        for stat in ("count", "first_offset", "last_offset")
    ]
    audit = {
        name: {"rows": 0, "defects": 0}
        for name in (
            "raw_train", "no_any_date", "without_l3_with_other_date", "l3_cohort",
            "l3_cohort_without_strictly_prior_upstream", "l3_cohort_with_upstream_tie",
            "l3_cohort_with_later_upstream_date",
        )
    }
    audit["upstream_date_cells_equal_l3"] = 0
    audit["upstream_date_cells_after_l3"] = 0
    audit["numeric_cells_kept"] = 0
    audit["numeric_cells_masked"] = 0
    audit["numeric_cells_masked_without_prior_station_date"] = 0
    audit["numeric_cells_masked_with_partial_prior_station_dates"] = 0

    def count(name, labels):
        for key, value in part_counts(labels).items():
            audit[name][key] += value

    batches = []
    previous_id = -1
    with (
        read_chunks(date_path, ["Id", *date_columns], "float64") as date_reader,
        read_chunks(numeric_path, ["Id", "Response", *numeric_columns], "float32") as num_reader,
    ):
        for dates, measurements in zip_longest(date_reader, num_reader):
            if dates is None or measurements is None:
                raise ValueError("The CSVs have different row counts")
            ids = measurements["Id"].to_numpy()
            if not np.array_equal(ids, dates["Id"].to_numpy()):
                raise ValueError("Id mismatch: expected original CSVs in the same Id order")
            if ids[0] <= previous_id or np.any(ids[1:] <= ids[:-1]):
                raise ValueError("Id must be unique and strictly increasing in both CSVs")
            previous_id = ids[-1]
            labels = measurements["Response"].to_numpy()
            if not np.isin(labels, [0, 1]).all():
                raise ValueError("Response must be binary")
            count("raw_train", labels)
            entry = dates[l3_columns].min(axis=1).to_numpy()
            start = dates[date_columns].min(axis=1).to_numpy()
            end = dates[date_columns].max(axis=1).to_numpy()
            if np.isinf(start).any() or np.isinf(end).any():
                raise ValueError("Found an infinite timestamp")
            eligible = ~np.isnan(entry)
            count("no_any_date", labels[np.isnan(start)])
            count("without_l3_with_other_date", labels[~eligible & ~np.isnan(start)])
            count("l3_cohort", labels[eligible])
            if not eligible.any():
                continue
            ids, labels, start, end, entry = (
                array[eligible] for array in (ids, labels, start, end, entry)
            )
            process = np.empty((len(ids), len(process_names)), dtype="float32")
            numeric = np.empty((len(ids), len(numeric_columns)), dtype="float32")
            any_prior = np.zeros(len(ids), dtype=bool)
            any_tie = np.zeros(len(ids), dtype=bool)
            any_later = np.zeros(len(ids), dtype=bool)
            offset = 0
            for index, station in enumerate(upstream):
                times = dates[date_groups[station]].to_numpy()[eligible]
                prior = times < entry[:, None]
                ties = times == entry[:, None]
                later = times > entry[:, None]
                any_tie |= ties.any(axis=1)
                any_later |= later.any(axis=1)
                audit["upstream_date_cells_equal_l3"] += int(ties.sum())
                audit["upstream_date_cells_after_l3"] += int(later.sum())
                counts = prior.sum(axis=1)
                any_prior |= counts > 0
                first = np.min(times, axis=1, where=prior, initial=np.inf) - start
                last = np.max(times, axis=1, where=prior, initial=-np.inf) - start
                first[counts == 0] = np.nan
                last[counts == 0] = np.nan
                process[:, 3 * index:3 * index + 3] = np.column_stack(
                    (counts, np.round(first, 2), np.round(last, 2))
                )
                columns = numeric_groups.get(station, [])
                if columns:
                    # Station-level availability proxy. D/F suffixes do not define a join.
                    values = measurements[columns].to_numpy()[eligible]
                    # Require the full known station date schema in the prefix.
                    # Missing and future dates then have the same effect.
                    available = counts == times.shape[1]
                    present = ~np.isnan(values)
                    audit["numeric_cells_masked_without_prior_station_date"] += int(
                        present[counts == 0].sum()
                    )
                    audit["numeric_cells_masked_with_partial_prior_station_dates"] += int(
                        present[(counts > 0) & ~available].sum()
                    )
                    audit["numeric_cells_masked"] += int(present[~available].sum())
                    audit["numeric_cells_kept"] += int(present[available].sum())
                    values[~available] = np.nan
                    numeric[:, offset:offset + len(columns)] = values
                    offset += len(columns)
            count("l3_cohort_without_strictly_prior_upstream", labels[~any_prior])
            count("l3_cohort_with_upstream_tie", labels[any_tie])
            count("l3_cohort_with_later_upstream_date", labels[any_later])
            start_ticks, end_ticks = (np.rint(t * 100).astype("int64") for t in (start, end))
            batches.append((ids, labels, start_ticks, end_ticks, process, numeric))
            if audit["raw_train"]["rows"] % (CHUNK_ROWS * 12) == 0:
                print(f"Read and matched {audit['raw_train']['rows']:,} rows", flush=True)

    if not batches:
        raise ValueError("No parts have an observed L3 entry")
    data = tuple(np.concatenate(arrays, axis=0) for arrays in zip(*batches, strict=True))
    return data, process_names, numeric_columns, audit


def chronological_split(start, end, labels):
    pre_holdout = np.sort(start[start < HOLDOUT_START])
    if not len(pre_holdout):
        raise ValueError("No eligible parts before the holdout")
    index = int(len(pre_holdout) * (1 - VALIDATION_FRACTION))
    val_start = pre_holdout[index]
    train_period = start < val_start
    val_period = (start >= val_start) & (start < HOLDOUT_START)
    train = np.flatnonzero(train_period & (end < val_start))
    val = np.flatnonzero(val_period & (end < HOLDOUT_START))
    holdout = np.flatnonzero(start >= HOLDOUT_START)

    summary = {"validation_start": val_start.item() / 100, "holdout_start": HOLDOUT_START / 100}
    for name, rows in (("train", train), ("validation", val), ("holdout", holdout)):
        if np.unique(labels[rows]).size != 2:
            raise ValueError(f"Both labels are required in {name}")
        summary[name] = {
            **part_counts(labels[rows]),
            "min_start": start[rows].min().item() / 100,
            "max_start": start[rows].max().item() / 100,
            "max_recorded_time": end[rows].max().item() / 100,
        }
    summary["purged_before_validation"] = part_counts(labels[train_period & (end >= val_start)])
    summary["purged_before_holdout"] = part_counts(labels[val_period & (end >= HOLDOUT_START)])
    return train, val, holdout, summary


def tune_model(train_x, train_y, val_x, val_y):
    trials = []
    for shape in CANDIDATES:
        print(f"Training {train_x.shape[1]} features, {shape}", flush=True)
        model = HistGradientBoostingClassifier(
            **FIXED_PARAMS, **shape, max_iter=MAX_ROUNDS, early_stopping=True,
        )
        model.fit(train_x, train_y, X_val=val_x, y_val=val_y)
        # Index 0 is the initial constant score, before any tree is fitted.
        best_round = int(np.argmax(model.validation_score_[1:])) + 1
        trial = {
            **shape,
            "iterations_run": int(model.n_iter_),
            "best_iteration": best_round,
            "validation_ap": float(model.validation_score_[best_round]),
        }
        trials.append(trial)
        print(json.dumps(trial), flush=True)

    winner = max(trials, key=lambda trial: trial["validation_ap"])
    model = HistGradientBoostingClassifier(
        **FIXED_PARAMS, **{key: winner[key] for key in CANDIDATES[0]},
        max_iter=winner["best_iteration"], early_stopping=False,
    )
    model.fit(train_x, train_y)
    scores = model.predict_proba(val_x)[:, 1]
    fitted_ap = average_precision_score(val_y, scores)
    if not math.isclose(fitted_ap, winner["validation_ap"], rel_tol=1e-9, abs_tol=1e-12):
        raise RuntimeError("The final fit did not reproduce the selected validation AP")
    return model, scores, winner, trials


def best_mcc_threshold(labels, scores):
    """Choose the higher threshold on an MCC tie, including predict-none."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(labels) - 1]
    selected = (ends + 1).astype("float64")
    tp = labels[order].cumsum()[ends].astype("float64")
    positives = float(labels.sum())
    n = len(labels)
    denominator = np.sqrt(selected * (n - selected) * positives * (n - positives))
    mcc = np.divide(
        n * tp - selected * positives, denominator,
        out=np.zeros_like(tp), where=denominator != 0,
    )
    best = int(np.argmax(mcc))
    if mcc[best] <= 0:
        return float(np.nextafter(sorted_scores[0], np.inf))
    return float(sorted_scores[ends[best]])


def inspection_metrics(labels, picks):
    flagged = int(picks.sum())
    caught = int(labels[picks].sum())
    return {
        "flagged": flagged,
        "flagged_fraction": flagged / len(labels),
        "caught": caught,
        "recall": caught / int(labels.sum()),
        "precision": caught / flagged if flagged else None,
        "mcc": float(matthews_corrcoef(labels, picks)),
    }


def evaluate(ids, labels, scores, threshold):
    k = (len(labels) * INSPECTION_PERCENT) // 100
    order = np.lexsort((ids, -scores))
    top = np.zeros(len(labels), dtype=bool)
    top[order[:k]] = True
    return {
        "ap": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "top_5_percent": inspection_metrics(labels, top),
        "fixed_threshold": inspection_metrics(labels, scores >= threshold),
    }


def run(root, threads):
    (ids, labels, start, end, process, numeric), process_names, numeric_names, audit = (
        extract_features(root)
    )
    train, val, holdout, splits = chronological_split(start, end, labels)
    print(json.dumps({"source_audit": audit, "time_split": splits}, indent=2), flush=True)
    chosen_models = {}
    for name, use_numeric in (("process_only", False), ("process_plus_numeric", True)):
        names = process_names + numeric_names if use_numeric else process_names
        train_x, val_x = (
            np.column_stack((process[rows], numeric[rows])) if use_numeric else process[rows]
            for rows in (train, val)
        )
        model, scores, winner, trials = tune_model(train_x, labels[train], val_x, labels[val])
        del train_x, val_x
        threshold = best_mcc_threshold(labels[val], scores)
        chosen_models[name] = (model, use_numeric, {
            "n_features": len(names),
            "trials": trials,
            "selected": winner,
            "estimator_params": model.get_params(),
            "threshold": threshold,
            "validation": evaluate(ids[val], labels[val], scores, threshold),
        })

    final_y, final_ids = labels[holdout], ids[holdout]
    results = {}
    for name, (model, use_numeric, result) in chosen_models.items():
        holdout_x = (
            np.column_stack((process[holdout], numeric[holdout])) if use_numeric
            else process[holdout]
        )
        scores = model.predict_proba(holdout_x)[:, 1]
        result["holdout"] = evaluate(final_ids, final_y, scores, result["threshold"])
        results[name] = result

    s24 = (process[holdout, process_names.index("L1_S24_count")] > 0).astype("float32")
    k = (len(final_y) * INSPECTION_PERCENT) // 100
    random_recall = k / len(final_y)
    return {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{package: version(package) for package in (
                "numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"
            )},
        },
        "estimator": "sklearn.ensemble.HistGradientBoostingClassifier",
        "source_audit": audit,
        "time_split": splits,
        "settings": {
            **FIXED_PARAMS, "candidate_max_iter": MAX_ROUNDS, "openmp_thread_limit": threads,
            "validation_fraction_before_purge": VALIDATION_FRACTION,
            "inspection_percent": INSPECTION_PERCENT,
        },
        "models": results,
        "holdout_baselines": {
            "random_uniform_without_replacement": {
                "constant_score_ap": float(final_y.mean()),
                "constant_score_roc_auc": 0.5,
                "expected_mcc": 0.0,
                "flagged": k,
                "expected_recall": random_recall,
                "expected_caught": random_recall * int(final_y.sum()),
            },
            "has_pre_l3_s24": evaluate(final_ids, final_y, s24, threshold=0.5),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("bosch_l3_results.json"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    with threadpool_limits(limits=args.threads, user_api="openmp"):
        result = run(args.data_dir, args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
