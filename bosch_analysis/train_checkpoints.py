"""D2: train the same model at every checkpoint on validation folds 1 and 2.

    python -m bosch_analysis.train_checkpoints --selected results/seol_extra_trees/selected.json

The model and its settings come from a results/<name>_<model>/selected.json, so
the only thing that changes between checkpoints is the input. L3 columns that
are empty in every needed row are dropped, so the L3 entry checkpoint has the
exact inputs of bosch_retrain/train_forest.py and must reproduce its scores.
The final period (start >= 1356.08) is never used.

Per-part scores go to data/analysis/scores/ (never commit). Results go to
analysis/d2_checkpoint_runs.json; bosch_analysis.publish logs them to MLflow.
"""

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from bosch_analysis.checkpoints import CHECKPOINT_NAMES, CHECKPOINTS, OUT_DIR as CP_DIR
from bosch_retrain.common import (
    FOLDS, SPLIT_SUMMARY_FILE, budget_size, load_cache, s24_scores, score_fold, split_rows,
    tree_inputs,
)

SCORES_DIR = Path("data/analysis/scores")
RESULTS_DIR = Path("analysis")
EXPERIMENT = "bosch-analysis"


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def data_hash():
    return hashlib.sha256(SPLIT_SUMMARY_FILE.read_bytes()).hexdigest()[:12]


def fold_rows(start, end):
    folds = {name: split_rows(start, end, lo, hi)[:2] for name, lo, hi in FOLDS}
    needed = np.unique(np.concatenate([rows for pair in folds.values() for rows in pair]))
    return folds, needed


def load_upstream(needed):
    """L3 entry features of the needed rows from data/retrain/cache.npz."""
    data, names = load_cache()
    base = {key: data[key] for key in ("ids", "labels", "start", "end")}
    process, numeric = data["process"][needed], data["numeric"][needed]
    s24 = s24_scores(data["process"], names["process"])
    del data
    return base, s24, process, numeric, names


def checkpoint_inputs(name, needed, up_process, up_numeric, up_names):
    """L0~L2 features + the non-empty L3 block of one checkpoint, as tree inputs.

    L3 checkpoints use the L3 entry L0~L2 features (cache.npz); first line end
    brings its own L0~L2 block cut at its cutoff, in the same column order.
    """
    summary = json.loads((CP_DIR / "build_summary.json").read_text(encoding="utf-8"))
    with np.load(CP_DIR / f"{name}.npz") as block:
        l3_process, l3_numeric = block["l3_process"][needed], block["l3_numeric"][needed]
        if "up_process" in block.files:
            up_process, up_numeric = block["up_process"][needed], block["up_numeric"][needed]
        info = {key: block[key] for key in ("remaining_stations", "remaining_measurements", "remaining_time",
                                             "remaining_time_last_record", "reached")}
    keep_p = np.flatnonzero(np.nansum(np.abs(l3_process), axis=0) > 0)
    keep_n = np.flatnonzero((~np.isnan(l3_numeric)).any(axis=0))
    process_names = up_names["process"] + [summary["l3_process_names"][i] for i in keep_p]
    process = np.hstack((up_process, l3_process[:, keep_p]))
    numeric = np.hstack((up_numeric, l3_numeric[:, keep_n]))
    del l3_process, l3_numeric
    matrix, n_indicators = tree_inputs(process, numeric, process_names)
    columns = {"l3_process_kept": len(keep_p), "l3_numeric_kept": len(keep_n),
               "columns": int(matrix.shape[1]), "indicators": n_indicators}
    return matrix, info, columns


def build_estimator(selected, n_jobs):
    module, _, cls = selected["estimator"].rpartition(".")
    estimator = getattr(importlib.import_module(module.replace("._forest", "")), cls)
    return estimator(**selected["params"], n_jobs=n_jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", default=list(CHECKPOINT_NAMES), choices=CHECKPOINT_NAMES)
    parser.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    selected = json.loads(args.selected.read_text(encoding="utf-8"))
    owner = args.selected.parent.name
    commit, dhash = git_commit(), data_hash()

    with np.load("data/retrain/cache.npz") as cache:
        start, end = cache["start"], cache["end"]
    folds, needed = fold_rows(start, end)
    base, s24, up_process, up_numeric, up_names = load_upstream(needed)
    position = np.full(len(base["labels"]), -1, dtype=np.int64)
    position[needed] = np.arange(len(needed))
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_file = RESULTS_DIR / "d2_checkpoint_runs.json"
    results = json.loads(results_file.read_text(encoding="utf-8")) if results_file.is_file() else {}

    for name in args.checkpoints:
        cp = next(c for c in CHECKPOINTS if c["name"] == name)
        tick = time.perf_counter()
        matrix, info, columns = checkpoint_inputs(name, needed, up_process, up_numeric, up_names)
        print(f"{name}: {columns}", flush=True)
        for fold, (train, evaluation) in folds.items():
            labels, ids = base["labels"], base["ids"]
            model = build_estimator(selected, args.n_jobs)
            fit_tick = time.perf_counter()
            model.fit(matrix[position[train]].tocsc(), labels[train])
            fit_seconds = round(time.perf_counter() - fit_tick, 1)
            scores = model.predict_proba(matrix[position[evaluation]])[:, 1]
            del model
            np.savez_compressed(SCORES_DIR / f"{name}_{fold}.npz", ids=ids[evaluation], scores=scores)
            row = score_fold(ids[evaluation], labels[evaluation], scores)
            row["fit_seconds"] = fit_seconds
            ev = position[evaluation]
            defects = labels[evaluation] == 1
            context = {
                "reached_share": float(info["reached"][needed][ev].mean()),
                "median_remaining_stations": float(np.median(info["remaining_stations"][needed][ev])),
                "median_remaining_time": float(np.median(info["remaining_time"][needed][ev])),
                "median_remaining_time_last_record": float(np.nanmedian(
                    info["remaining_time_last_record"][needed][ev])),
                "median_remaining_measurements": float(np.median(info["remaining_measurements"][needed][ev])),
                "defect_median_remaining_stations": float(np.median(info["remaining_stations"][needed][ev][defects])),
            }
            baselines = {
                "random_recall_at_5": budget_size(len(evaluation), 5) / len(evaluation),
                "s24_recall_at_5": score_fold(ids[evaluation], labels[evaluation], s24[evaluation])["recall_at_5"],
            }
            results.setdefault(name, {})[fold] = {
                "metrics": {**row, **context, **baselines},
                "tags": {"owner": "seol", "task": "D2", "checkpoint": name, "checkpoint_label": cp["label"],
                         "checkpoint_order": cp["order"], "fold": fold, "model_source": owner,
                         "candidate": selected["candidate"], "git_commit": commit, "data_hash": dhash},
                "params": {**{f"model.{k}": v for k, v in selected["params"].items()}, **columns,
                           "estimator": selected["estimator"]},
            }
            print(f"{name} {fold}: recall@5 {row['recall_at_5']:.4f} ({row['caught']}/{row['n_defects']}) "
                  f"AP {row['ap']:.5f} AUC {row['roc_auc']:.4f} fit {fit_seconds}s", flush=True)
        del matrix
        results_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"{name} finished in {time.perf_counter() - tick:.0f}s", flush=True)


if __name__ == "__main__":
    main()
