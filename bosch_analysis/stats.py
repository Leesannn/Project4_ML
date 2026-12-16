"""Bootstrap intervals for recall at an inspection budget, same tie rule as common.top_k_mask."""

import numpy as np

from bosch_retrain.common import SEED, budget_size

N_BOOT = 1000


def ranking(ids, scores):
    """Inspection order: highest score first, ties by ascending Id."""
    return np.lexsort((ids, -np.asarray(scores, dtype=np.float64)))


def boot_weights(n, n_boot=N_BOOT, seed=SEED):
    """Resample counts per part; reuse the same draws for every model of one fold (paired)."""
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.bincount(rng.integers(0, n, n), minlength=n)


def weighted_recall(order, labels, weights, percent=5):
    """Recall at budget on a resample: the top k resampled parts in inspection order."""
    n = int(weights.sum())
    k = budget_size(n, percent)
    w = weights[order]
    y = labels[order]
    cum = np.cumsum(w)
    cut = int(np.searchsorted(cum, k))  # first position where cum >= k
    caught = float((w[:cut] * y[:cut]).sum())
    taken = cum[cut - 1] if cut else 0
    caught += (k - taken) * y[cut]
    defects = float((w * y).sum())
    return caught / defects if defects else np.nan


def interval(values, level=0.95):
    values = np.asarray(values, dtype=np.float64)
    lo, hi = np.nanquantile(values, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def jaccard(a, b):
    return float((a & b).sum() / (a | b).sum())
