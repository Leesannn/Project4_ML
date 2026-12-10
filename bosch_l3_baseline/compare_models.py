"""Fit the four additional scikit-learn baselines on the same Bosch time split."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import sklearn
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from bosch_l3_baseline.train import (
    CHUNK_ROWS,
    INSPECTION_PERCENT,
    SEED,
    best_mcc_threshold,
    chronological_split,
    evaluate,
    extract_features,
)


def sparse_inputs(process, numeric, rows, indicator_columns):
    blocks = []
    for i in range(0, len(rows), CHUNK_ROWS):
        indices = rows[i:i + CHUNK_ROWS]
        values = np.column_stack((process[indices], numeric[indices]))
        observed = ~np.isnan(values[:, indicator_columns])
        values[np.isnan(values)] = 0.0
        blocks.append(sparse.hstack(
            (sparse.csr_matrix(values), sparse.csr_matrix(observed, dtype="float32")),
            format="csr",
        ))
    return sparse.vstack(blocks, format="csr")


def candidates(threads):
    forest = {
        "n_estimators": 64,
        "max_features": "sqrt",
        "min_samples_leaf": 100,
        "n_jobs": threads,
        "random_state": SEED,
    }
    return {
        "random_forest": [
            RandomForestClassifier(**forest, max_depth=depth, bootstrap=True)
            for depth in (8, 12)
        ],
        "extra_trees": [
            ExtraTreesClassifier(**forest, max_depth=depth, bootstrap=False)
            for depth in (8, 12)
        ],
        "decision_tree": [
            DecisionTreeClassifier(max_depth=depth, min_samples_leaf=200, random_state=SEED)
            for depth in (4, 8)
        ],
        "logistic_regression": [
            LogisticRegression(alpha=alpha, solver="lbfgs", max_iter=300, tol=1e-4)
            for alpha in (10.0, 100.0)
        ],
    }


def select_candidate(name, estimators, train_x, train_y, val_x, val_y):
    trials = []
    for estimator in estimators:
        params = estimator.get_params()
        print(f"Fitting {name}: {json.dumps(params)}", flush=True)
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(train_x, train_y)
        scores = estimator.predict_proba(val_x)[:, 1]
        trial = {
            "parameters": params,
            "validation_ap": float(average_precision_score(val_y, scores)),
            "convergence_warnings": [
                str(notice.message) for notice in notices
                if issubclass(notice.category, ConvergenceWarning)
            ],
        }
        if hasattr(estimator, "n_iter_"):
            trial["iterations_run"] = int(estimator.n_iter_.max())
        trials.append((estimator, scores, trial))
        print(f"Validation AP for {name}: {trial['validation_ap']:.8f}", flush=True)

    model, scores, selected = max(trials, key=lambda trial: trial[2]["validation_ap"])
    threshold = best_mcc_threshold(val_y, scores)
    return model, scores, threshold, selected, [trial for _, _, trial in trials]


def run(data_dir, threads):
    (ids, labels, start, end, process, numeric), process_names, numeric_names, audit = (
        extract_features(data_dir)
    )
    train, val, holdout, splits = chronological_split(start, end, labels)
    print(json.dumps(splits, indent=2), flush=True)
    source_features = len(process_names) + len(numeric_names)
    # Count features are always observed. An indicator for each time and
    # measurement feature distinguishes a measured zero from a missing value.
    indicator_columns = np.flatnonzero(
        [not name.endswith("_count") for name in process_names] + [True] * len(numeric_names)
    )
    train_x, val_x, holdout_x = (
        sparse_inputs(process, numeric, rows, indicator_columns) for rows in (train, val, holdout)
    )
    del process, numeric
    print(f"Prepared {source_features} source features plus {len(indicator_columns)} indicators", flush=True)

    chosen = {}
    tree_train_x = train_x.tocsc()
    for name, estimators in candidates(threads).items():
        if name == "logistic_regression":
            del tree_train_x
            scaler = StandardScaler(with_mean=False)
            fit_x = scaler.fit_transform(train_x)
            model_val_x = scaler.transform(val_x)
            model_holdout_x = scaler.transform(holdout_x)
        else:
            fit_x, model_val_x, model_holdout_x = tree_train_x, val_x, holdout_x
        model, scores, threshold, selected, trials = select_candidate(
            name, estimators, fit_x, labels[train], model_val_x, labels[val],
        )
        chosen[name] = (model, model_holdout_x, {
            "estimator": f"{type(model).__module__}.{type(model).__name__}",
            "selected": selected,
            "trials": trials,
            "threshold": threshold,
            "validation": evaluate(ids[val], labels[val], scores, threshold),
        })
        del fit_x, model_val_x

    del train_x
    evaluation = {}
    for name, (model, model_holdout_x, result) in chosen.items():
        scores = model.predict_proba(model_holdout_x)[:, 1]
        result["holdout"] = evaluate(ids[holdout], labels[holdout], scores, result["threshold"])
        evaluation[name] = result
        print(
            f"Holdout {name}: ROC-AUC {result['holdout']['roc_auc']:.8f}, "
            f"top {INSPECTION_PERCENT}% caught {result['holdout']['top_5_percent']['caught']}",
            flush=True,
        )

    return {
        "scikit_learn": sklearn.__version__,
        "source_audit": audit,
        "time_split": splits,
        "settings": {
            "source_features": source_features,
            "availability_indicators": len(indicator_columns),
            "missing_value_fill": 0.0,
            "logistic_scaling": "StandardScaler(with_mean=False), fit on training rows",
            "selection": "maximum validation AP; first candidate on ties",
            "seed": SEED,
            "openmp_thread_limit": threads,
            "inspection_percent": INSPECTION_PERCENT,
        },
        "models": evaluation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("bosch_l3_baseline/model_comparison.json"))
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    with threadpool_limits(limits=args.threads):
        result = run(args.data_dir, args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
