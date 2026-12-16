"""Grid search for a forest model (ExtraTrees or RandomForest) on validation folds 1 and 2.

    python -m bosch_retrain.train_forest --config results/seol_extra_trees/config.yaml

Writes candidates.csv, selected.json and run_info.json next to the config.
n_estimators is grown with warm_start: a forest of 128 trees is the 64-tree
forest plus 64 more trees, exactly as if fitted from scratch with the same seed.
The final period (start >= 1356.08) is never loaded here.
"""

import argparse
import csv
import itertools
import json
import os
import platform
import subprocess
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from bosch_retrain.common import (
    BUDGETS, FOLDS, SEED, budget_size, count_check, load_cache, s24_scores, score_fold, split_rows,
    tree_inputs,
)

ESTIMATORS = {"extra_trees": ExtraTreesClassifier, "random_forest": RandomForestClassifier}
CSV_COLUMNS = [
    "model", "candidate", "params", "fold", "n_parts", "n_defects", "k", "caught",
    "recall_at_5", "ap", "roc_auc", "mcc_at_5", "recall_at_1", "recall_at_2", "recall_at_10",
    "fit_seconds",
]
SEARCHED = ("max_depth", "min_samples_leaf", "n_estimators")


def candidate_grid(config):
    grid = config["grid"]
    prefix = config.get("candidate_prefix", config["model"])
    shapes = list(itertools.product(grid["max_depth"], grid["min_samples_leaf"]))
    sizes = sorted(grid["n_estimators"])
    count = len(shapes) * len(sizes)
    if count > 30:
        raise ValueError(f"{count} candidates: the guide allows at most 30 per model")
    names, number = {}, 1
    for shape in shapes:
        for size in sizes:
            names[(*shape, size)] = f"{prefix}_{number:02d}"
            number += 1
    return shapes, sizes, names


def machine_info():
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in (
                "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual",
            )
        ]

    memory_gb = None
    if os.name == "nt":
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        memory_gb = round(status.ullTotalPhys / 2**30, 1)
    elif hasattr(os, "sysconf"):
        memory_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    return {"cpu": platform.processor(), "cpu_count": os.cpu_count(), "memory_gb": memory_gb}


def git_commit():
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain", "--", "bosch_retrain"], capture_output=True,
            text=True, check=True,
        ).stdout.strip())
        return {"commit": commit, "bosch_retrain_uncommitted_changes": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None}


def mean_metrics(rows):
    keys = ("recall_at_1", "recall_at_2", "recall_at_5", "recall_at_10", "ap", "roc_auc",
            "mcc_at_5", "precision_at_5")
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scores-dir", type=Path, default=None,
                        help="optional folder for per-part validation scores (never commit)")
    parser.add_argument("--progress", type=Path, default=None,
                        help="JSON lines file of finished candidate x fold rows; "
                             "a rerun skips settings already in it (never commit)")
    args = parser.parse_args()
    began = time.perf_counter()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = args.config.parent
    estimator_class = ESTIMATORS[config["model"]]
    shapes, sizes, names = candidate_grid(config)
    fixed = {**config["fixed"], "random_state": SEED}
    n_jobs = int(config.get("n_jobs", os.cpu_count()))

    data, feature_names = load_cache()
    ids, labels, start, end = (data[key] for key in ("ids", "labels", "start", "end"))
    checks = count_check(labels, start, end)
    run_info = {
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git": git_commit(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "scikit-learn", "numpy", "scipy", "pandas", "pyyaml")},
        "seed": SEED,
        "n_jobs": n_jobs,
        "machine": machine_info(),
        "count_check": checks,
    }
    if not checks["all_ok"]:
        (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
        raise SystemExit("Count check FAILED: counts differ from the guide, training stopped.")
    print("Count check passed", flush=True)

    folds = {name: split_rows(start, end, lo, hi)[:2] for name, lo, hi in FOLDS}
    needed = np.unique(np.concatenate([rows for pair in folds.values() for rows in pair]))
    process_names = feature_names["process"]
    s24 = s24_scores(data["process"], process_names)
    matrix, n_indicators = tree_inputs(data["process"], data["numeric"], process_names, needed)
    position = np.full(len(labels), -1, dtype=np.int64)
    position[needed] = np.arange(len(needed))
    del data
    print(f"Inputs: {matrix.shape[1]} columns ({n_indicators} indicators), {matrix.nnz:,} non-zeros",
          flush=True)

    baselines = {}
    results = {name: {} for name in names.values()}
    if args.progress and args.progress.is_file():
        for line in args.progress.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done = json.loads(line)
                if done["candidate"] in results:
                    results[done["candidate"]][done["fold"]] = done["row"]
    for fold, (train, evaluation) in folds.items():
        fold_began = time.perf_counter()
        train_x = matrix[position[train]].tocsc()
        eval_x = matrix[position[evaluation]]
        train_y, eval_y, eval_ids = labels[train], labels[evaluation], ids[evaluation]
        s24_row = score_fold(eval_ids, eval_y, s24[evaluation])
        baselines[fold] = {
            "random_expected_recall": {
                str(p): budget_size(len(eval_y), p) / len(eval_y) for p in BUDGETS
            },
            "s24": s24_row,
        }
        for depth, leaf in shapes:
            # warm_start chains all tree counts of one shape, so a shape is
            # skipped only when every tree count is already recorded.
            if all(fold in results[names[(depth, leaf, size)]] for size in sizes):
                print(f"{fold} depth={depth} leaf={leaf}: already in progress file, skipped", flush=True)
                continue
            model = estimator_class(
                **fixed, max_depth=depth, min_samples_leaf=leaf, n_estimators=sizes[0],
                n_jobs=n_jobs, warm_start=True,
            )
            fit_seconds = 0.0
            for size in sizes:
                model.set_params(n_estimators=size)
                tick = time.perf_counter()
                model.fit(train_x, train_y)
                fit_seconds += time.perf_counter() - tick
                scores = model.predict_proba(eval_x)[:, 1]
                name = names[(depth, leaf, size)]
                row = score_fold(eval_ids, eval_y, scores)
                row["fit_seconds"] = round(fit_seconds, 1)
                results[name][fold] = row
                if args.progress:
                    with args.progress.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({"candidate": name, "fold": fold, "row": row}) + "\n")
                if args.scores_dir:
                    args.scores_dir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(args.scores_dir / f"{name}_{fold}.npz", ids=eval_ids, scores=scores)
                print(f"{fold} {name} depth={depth} leaf={leaf} trees={size}: "
                      f"recall@5 {row['recall_at_5']:.4f} ({row['caught']}/{row['n_defects']}) "
                      f"AP {row['ap']:.5f} AUC {row['roc_auc']:.4f} fit {fit_seconds:.0f}s", flush=True)
            del model
        del train_x, eval_x
        print(f"{fold} finished in {time.perf_counter() - fold_began:.0f}s", flush=True)

    with (out_dir / "candidates.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for (depth, leaf, size), name in names.items():
            params = {"n_estimators": size, "max_depth": depth, "min_samples_leaf": leaf,
                      "max_features": fixed.get("max_features")}
            for fold in folds:
                writer.writerow({"model": config["model"], "candidate": name,
                                 "params": json.dumps(params), "fold": fold, **results[name][fold]})

    summary = []
    for (depth, leaf, size), name in names.items():
        rows = [results[name][fold] for fold in folds]
        means = mean_metrics(rows)
        beats_random = all(
            results[name][fold]["recall_at_5"] > baselines[fold]["random_expected_recall"]["5"]
            for fold in folds
        )
        beats_s24 = all(
            results[name][fold]["recall_at_5"] > baselines[fold]["s24"]["recall_at_5"]
            for fold in folds
        )
        summary.append({
            "candidate": name,
            "params": {"max_depth": depth, "min_samples_leaf": leaf, "n_estimators": size},
            "mean": means, "passes_elimination": beats_random and beats_s24,
            "beats_random_both_folds": beats_random, "beats_s24_both_folds": beats_s24,
        })
    # Primary metric first, AP second; grid order (Python's stable max) on exact ties.
    best = max(summary, key=lambda item: (item["mean"]["recall_at_5"], item["mean"]["ap"]))
    best_name = best["candidate"]
    ranking = sorted(summary, key=lambda item: (-item["mean"]["recall_at_5"], -item["mean"]["ap"]))
    selected = {
        "model": config["model"],
        "estimator": f"{estimator_class.__module__}.{estimator_class.__name__}",
        "candidate": best_name,
        "params": {**fixed, **best["params"]},
        "selection_rule": "highest mean recall_at_5 over fold1 and fold2; ties by mean AP",
        "folds": {fold: results[best_name][fold] for fold in folds},
        "mean": best["mean"],
        "passes_elimination": best["passes_elimination"],
        "beats_random_both_folds": best["beats_random_both_folds"],
        "beats_s24_both_folds": best["beats_s24_both_folds"],
        "boosting_iterations": None,
        "reason": "",
        "baselines": baselines,
        "ranking_top5": [
            {"candidate": item["candidate"], **item["params"],
             "mean_recall_at_5": item["mean"]["recall_at_5"], "mean_ap": item["mean"]["ap"]}
            for item in ranking[:5]
        ],
        "n_candidates": len(summary),
    }
    (out_dir / "selected.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    run_info["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
    run_info["seconds"] = round(time.perf_counter() - began, 1)
    run_info["inputs"] = {"columns": int(matrix.shape[1]), "indicators": n_indicators}
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {best_name}: {json.dumps(best['params'])} "
          f"mean recall@5 {best['mean']['recall_at_5']:.4f} AP {best['mean']['ap']:.5f}", flush=True)


if __name__ == "__main__":
    main()
