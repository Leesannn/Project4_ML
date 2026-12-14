"""D4: keep every defect and 10, 25 or 50% of good parts; does the ranking change?

    python -m bosch_analysis.reduce --selected results/seol_extra_trees/selected.json

Runs at the L3 entry checkpoint with the D2 model. Good parts are sampled per
time window (50 equal-count windows of start time inside each fold's training
rows) so every period keeps the same share. Evaluation rows are never reduced.
The full-data reference is D2's l3_entry scores (data/analysis/scores/).
Writes analysis/d4_reduction_table.csv and .json (bosch_analysis.publish logs them to MLflow).
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from bosch_analysis.stats import boot_weights, interval, jaccard, ranking, weighted_recall
from bosch_analysis.train_checkpoints import (
    RESULTS_DIR, SCORES_DIR, build_estimator, data_hash, fold_rows, git_commit,
)
from bosch_retrain.common import PRIMARY_BUDGET, SEED, budget_size, load_cache, score_fold, top_k_mask, tree_inputs

FRACTIONS = (0.10, 0.25, 0.50)
WINDOWS = 50


def sample_train(train, labels, start, fraction, seed=SEED):
    """All defects + `fraction` of good parts in every start-time window."""
    rng = np.random.default_rng(seed)
    good = train[labels[train] == 0]
    edges = np.quantile(start[good], np.linspace(0, 1, WINDOWS + 1))
    window = np.clip(np.searchsorted(edges, start[good], side="right") - 1, 0, WINDOWS - 1)
    kept, shares = [], []
    for w in range(WINDOWS):
        members = good[window == w]
        take = int(round(fraction * len(members)))
        kept.append(rng.choice(members, size=take, replace=False))
        shares.append(take / len(members) if len(members) else fraction)
    rows = np.sort(np.concatenate([train[labels[train] == 1], *kept]))
    return rows, float(np.max(np.abs(np.array(shares) - fraction)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    selected = json.loads(args.selected.read_text(encoding="utf-8"))

    data, names = load_cache()
    ids, labels, start, end = (data[key] for key in ("ids", "labels", "start", "end"))
    folds, needed = fold_rows(start, end)
    matrix, _ = tree_inputs(data["process"], data["numeric"], names["process"], needed)
    del data
    position = np.full(len(labels), -1, dtype=np.int64)
    position[needed] = np.arange(len(needed))

    commit, dhash = git_commit(), data_hash()
    rows = []
    for fold, (train, evaluation) in folds.items():
        eval_ids, eval_y = ids[evaluation], labels[evaluation].astype(np.int64)
        with np.load(SCORES_DIR / f"l3_entry_{fold}.npz") as saved:
            if not np.array_equal(saved["ids"], eval_ids):
                raise ValueError("D2 l3_entry scores do not match the evaluation rows")
            full_scores = saved["scores"]
        k = budget_size(len(eval_ids), PRIMARY_BUDGET)
        full_picks = top_k_mask(eval_ids, full_scores, k)
        full_row = score_fold(eval_ids, eval_y, full_scores)
        reduced = {}
        for fraction in FRACTIONS:
            sample, max_share_gap = sample_train(train, labels, start, fraction)
            model = build_estimator(selected, args.n_jobs)
            tick = time.perf_counter()
            model.fit(matrix[position[sample]].tocsc(), labels[sample])
            fit_seconds = round(time.perf_counter() - tick, 1)
            scores = model.predict_proba(matrix[position[evaluation]])[:, 1]
            del model
            np.savez_compressed(SCORES_DIR / f"reduce_{int(fraction * 100)}_{fold}.npz", ids=eval_ids, scores=scores)
            reduced[fraction] = scores
            row = score_fold(eval_ids, eval_y, scores)
            picks = top_k_mask(eval_ids, scores, k)
            rows.append({
                "fold": fold, "good_fraction": fraction, "train_parts": len(sample),
                "train_defects": int(labels[sample].sum()), "full_train_parts": len(train),
                "max_window_share_gap": round(max_share_gap, 5), "fit_seconds": fit_seconds,
                "recall_at_5": round(row["recall_at_5"], 4), "full_recall_at_5": round(full_row["recall_at_5"], 4),
                "recall_diff": round(row["recall_at_5"] - full_row["recall_at_5"], 4),
                "ap": round(row["ap"], 5), "full_ap": round(full_row["ap"], 5),
                "top5_jaccard": round(jaccard(picks, full_picks), 4),
                "spearman": round(float(spearmanr(scores, full_scores).statistic), 4),
            })
            print(json.dumps(rows[-1]), flush=True)
            rows[-1]["tags"] = {"owner": "seol", "task": "D4", "checkpoint": "l3_entry", "fold": fold,
                                "candidate": selected["candidate"], "git_commit": commit, "data_hash": dhash}
        # Paired bootstrap of the recall difference (same resampled parts for both models).
        orders = {"full": ranking(eval_ids, full_scores),
                  **{f: ranking(eval_ids, s) for f, s in reduced.items()}}
        diffs = {f: [] for f in FRACTIONS}
        for weights in boot_weights(len(eval_ids)):
            base = weighted_recall(orders["full"], eval_y, weights)
            for fraction in FRACTIONS:
                diffs[fraction].append(weighted_recall(orders[fraction], eval_y, weights) - base)
        for row in rows:
            if row["fold"] == fold:
                row["diff_ci95_low"], row["diff_ci95_high"] = (
                    round(v, 4) for v in interval(diffs[row["good_fraction"]]))
                row["diff_within_noise"] = row["diff_ci95_low"] <= 0 <= row["diff_ci95_high"]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "d4_reduction_table.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[key for key in rows[0] if key != "tags"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS_DIR / "d4_reduction_table.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
