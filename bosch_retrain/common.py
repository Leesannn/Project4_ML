"""Shared split boundaries, count checks and metrics for the Bosch retraining.

Every team member imports this module so that the folds, the inspection budget,
the tie rule and the metrics are identical across models.
Times are integer hundredths (1356.08 -> 135608) to avoid float boundary errors.
"""

import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

SEED = 42
CACHE_DIR = Path("data/retrain")
CACHE_FILE = CACHE_DIR / "cache.npz"
NAMES_FILE = CACHE_DIR / "feature_names.json"
SPLIT_SUMMARY_FILE = CACHE_DIR / "split_summary.json"

BUDGETS = (1, 2, 5, 10)  # percent of evaluated parts sent to re-inspection
PRIMARY_BUDGET = 5

# (name, evaluation start, evaluation end or None). Training uses parts that
# ended strictly before the evaluation start.
FOLDS = (
    ("fold1", 87570, 108656),
    ("fold2", 108656, 135608),
)
FINAL = ("final", 135608, None)

# Decision 2 table of the retraining guide (Dec 11, 2026).
EXPECTED_COUNTS = {
    "fold1": {"eval": (176264, 988), "train": (582349, 4263), "purged": 6454},
    "fold2": {"eval": (180745, 577), "train": (761596, 5326), "purged": 3471},
    "final": {"eval": (237346, 965), "train": (944047, 5897), "purged": 1765},
}
EXPECTED_COHORT = (1183158, 6875)


def split_rows(start, end, eval_start, eval_end):
    """Return (train rows, evaluation rows, purged mask) for one period."""
    in_eval = start >= eval_start
    if eval_end is not None:
        in_eval &= start < eval_end
    before = start < eval_start
    train = np.flatnonzero(before & (end < eval_start))
    purged = before & (end >= eval_start)
    return train, np.flatnonzero(in_eval), purged


def all_splits(start, end):
    return {
        name: split_rows(start, end, lo, hi) for name, lo, hi in (*FOLDS, FINAL)
    }


def count_check(labels, start, end):
    """Compare every period's part and defect counts with the guide table."""
    checks = {"cohort": {
        "parts": int(labels.size), "defects": int(labels.sum()),
        "expected": list(EXPECTED_COHORT),
    }}
    checks["cohort"]["ok"] = (labels.size, int(labels.sum())) == EXPECTED_COHORT
    for name, (train, evaluation, purged) in all_splits(start, end).items():
        expected = EXPECTED_COUNTS[name]
        got = {
            "eval": (len(evaluation), int(labels[evaluation].sum())),
            "train": (len(train), int(labels[train].sum())),
            "purged": int(purged.sum()),
        }
        checks[name] = {
            "eval_parts": got["eval"][0], "eval_defects": got["eval"][1],
            "train_parts": got["train"][0], "train_defects": got["train"][1],
            "purged_parts": got["purged"],
            "ok": got == {key: expected[key] for key in got},
        }
    checks["all_ok"] = all(value["ok"] for key, value in checks.items() if key != "all_ok")
    return checks


def budget_size(n_parts, percent):
    """Number of parts to inspect: ceil(n_parts * percent / 100) in integers."""
    return -(-n_parts * percent // 100)


def top_k_mask(ids, scores, k):
    """Highest scores first; ties broken by ascending Id."""
    order = np.lexsort((ids, -scores))
    picks = np.zeros(len(scores), dtype=bool)
    picks[order[:k]] = True
    return picks


def score_fold(ids, labels, scores):
    """All metrics for one evaluation period, as used in candidates.csv."""
    labels = np.asarray(labels).astype(np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    n_parts, n_defects = len(labels), int(labels.sum())
    row = {"n_parts": n_parts, "n_defects": n_defects}
    for percent in BUDGETS:
        k = budget_size(n_parts, percent)
        picks = top_k_mask(ids, scores, k)
        caught = int(labels[picks].sum())
        row[f"recall_at_{percent}"] = caught / n_defects
        if percent == PRIMARY_BUDGET:
            row["k"] = k
            row["caught"] = caught
            row["precision_at_5"] = caught / k
            row["mcc_at_5"] = float(matthews_corrcoef(labels, picks))
        else:
            row[f"caught_at_{percent}"] = caught
    row["ap"] = float(average_precision_score(labels, scores))
    row["roc_auc"] = float(roc_auc_score(labels, scores))
    return row


def load_cache():
    if not CACHE_FILE.is_file():
        raise FileNotFoundError(f"{CACHE_FILE} not found: run python -m bosch_retrain.build_cache first")
    with np.load(CACHE_FILE) as cache:
        data = {key: cache[key] for key in cache.files}
    names = json.loads(NAMES_FILE.read_text(encoding="utf-8"))
    return data, names


def tree_inputs(process, numeric, process_names, rows=None, chunk=16_384):
    """810 source columns with NaN -> 0 plus 781 observed-value indicators (CSR).

    Same encoding as bosch_l3_baseline/compare_models.py: count columns are
    always observed, every offset and measurement column gets an indicator.
    """
    indicator = np.flatnonzero(
        [not name.endswith("_count") for name in process_names] + [True] * numeric.shape[1]
    )
    rows = np.arange(len(process)) if rows is None else rows
    blocks = []
    for i in range(0, len(rows), chunk):
        index = rows[i:i + chunk]
        values = np.column_stack((process[index], numeric[index]))
        observed = ~np.isnan(values[:, indicator])
        values[np.isnan(values)] = 0.0
        blocks.append(sparse.hstack(
            (sparse.csr_matrix(values), sparse.csr_matrix(observed, dtype="float32")),
            format="csr",
        ))
    return sparse.vstack(blocks, format="csr"), len(indicator)


def s24_scores(process, process_names):
    """S24 rule: parts with any pre-L3 L1_S24 record first."""
    return (process[:, process_names.index("L1_S24_count")] > 0).astype("float64")
