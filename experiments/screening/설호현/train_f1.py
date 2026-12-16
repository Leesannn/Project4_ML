"""Fit and compare the five December 16 model families on the prepared time split."""

import argparse
import gc
import json
from fractions import Fraction
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy import sparse
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits


THREADS = 6
THRESHOLD = 0.5
CHUNK = 8192
WEIGHT_STEPS = (1, 3, 5, 8, 12, 18, 25, 35, 50, 75, 100)
SEARCH = {
    DecisionTreeClassifier: (
        {},
        ('max_depth', 'min_samples_leaf', 'max_features'),
        [(9, 20, 128, 1), (10, 24, 64, 8), (13, 12, 96, 25), (8, 64, 48, 50)],
        'max_depth', (5, 7, 8, 9, 10, 11, 13, 15),
    ),
    RandomForestClassifier: (
        {'n_jobs': THREADS, 'bootstrap': True},
        ('n_estimators', 'max_depth', 'min_samples_leaf', 'max_features', 'max_samples'),
        [(24, 12, 12, 'sqrt', .50, 1), (28, 12, 10, 42, .45, 8),
         (28, 14, 7, 48, .40, 25), (24, 9, 28, 24, .35, 50)],
        'n_estimators', (18, 24, 28, 36, 44),
    ),
    LogisticRegression: (
        {'solver': 'lbfgs', 'l1_ratio': 0.0, 'max_iter': 200, 'tol': 0.001},
        ('C',), [(1.0, 1), (.10, 8), (.03, 25), (.01, 50)],
        'C', (.003, .01, .03, .10, .30, 1.0, 3.0),
    ),
    HistGradientBoostingClassifier: (
        {'max_bins': 63, 'early_stopping': False},
        ('max_iter', 'learning_rate', 'max_leaf_nodes', 'min_samples_leaf', 'l2_regularization', 'max_features'),
        [(55, .12, 31, 28, 0.0, .26, 1), (50, .14, 31, 48, .5, .30, 8),
         (55, .12, 23, 64, 1.0, .25, 25), (38, .15, 15, 96, 2.0, .23, 50)],
        'max_iter', (28, 38, 45, 50, 55, 65, 75),
    ),
    ExtraTreesClassifier: (
        {'n_jobs': THREADS},
        ('n_estimators', 'max_depth', 'min_samples_leaf', 'max_features', 'bootstrap', 'max_samples'),
        [(20, 11, 16, 'sqrt', False, None, 1), (24, 13, 12, 40, True, .55, 8),
         (28, 15, 7, 48, True, .50, 25), (20, 9, 36, 28, True, .40, 50)],
        'max_depth', (7, 9, 11, 13, 15, 17),
    ),
}


def save(work_dir, name, value):
    path = work_dir / name
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def fraction_scores(counts):
    tp, fn, fp, tn = (counts[k] for k in ('tp', 'fn', 'fp', 'tn'))
    totals = {
        'f1': (2 * tp, 2 * tp + fp + fn, '실제 불량과 불량 예측이 모두 0건'),
        'recall': (tp, tp + fn, '실제 불량이 0건'),
        'precision': (tp, tp + fp, '불량 예측이 0건'),
        'fpr': (fp, fp + tn, '실제 정상 제품이 0건'),
    }
    values, missing = {}, {}
    for key, (numerator, denominator, reason) in totals.items():
        if denominator:
            values[key] = Fraction(numerator, denominator)
        elif key == 'precision' and tp + fn:
            values[key] = Fraction(0)
        else:
            values[key] = None
            missing[key] = reason
    return values, missing


def measure(model, x, actual):
    positive_col = np.flatnonzero(model.classes_ == 1).item()
    predicted = model.predict_proba(x)[:, positive_col] >= THRESHOLD
    positive = actual == 1
    counts = {
        'tp': int(np.count_nonzero(predicted & positive)),
        'fn': int(np.count_nonzero(~predicted & positive)),
        'fp': int(np.count_nonzero(predicted & ~positive)),
        'tn': int(np.count_nonzero(~predicted & ~positive)),
    }
    values, missing = fraction_scores(counts)
    return counts | {key: float(value) if value is not None else None for key, value in values.items()} | {'missing': missing}


def ranking_key(record):
    scores, _ = fraction_scores(record['validation'])
    return tuple(Fraction(-1) if scores[k] is None else scores[k] for k in ('f1', 'recall'))


def sparse_rows(matrix, dtype=np.float32):
    chunks = [sparse.csr_matrix(matrix[start:start + CHUNK], dtype=dtype)
              for start in range(0, len(matrix), CHUNK)]
    return sparse.vstack(chunks, format='csr')


def class_weight(weight):
    return None if weight == 1 else {0: 1, 1: weight}


def initial_params(fixed, fields, wide):
    return [fixed | dict(zip(fields, row[:-1])) | {'class_weight': class_weight(row[-1])} for row in wide]


def adjacent_values(value, choices):
    index = choices.index(value)
    return choices[max(0, index - 1):index] + choices[index + 1:index + 2]


def neighbors(anchor, structural_field, structural_steps):
    weight = anchor['class_weight']
    base_weight = 1 if weight is None else weight[1]
    size = anchor[structural_field]
    near_weights = adjacent_values(base_weight, WEIGHT_STEPS)
    near_sizes = adjacent_values(size, structural_steps)
    yield from (anchor | {'class_weight': class_weight(value)} for value in near_weights)
    yield from (anchor | {structural_field: value} for value in reversed(near_sizes))
    yield from (anchor | {structural_field: size_neighbor, 'class_weight': class_weight(weight_neighbor)}
                for size_neighbor in reversed(near_sizes) for weight_neighbor in near_weights)


def fit_candidate(cls, params, model_data, record):
    train, y_train, val, y_val = model_data
    began = perf_counter()
    estimator = None
    try:
        estimator = cls(**params)
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter('always', ConvergenceWarning)
            estimator.fit(train, y_train)
            record['validation'] = measure(estimator, val, y_val)
        record['actual_params'] = estimator.get_params(deep=False)
        record['warnings'] = [str(notice.message) for notice in notices]
        if hasattr(estimator, 'n_iter_'):
            record['actual_iterations'] = np.asarray(estimator.n_iter_).tolist()
    except Exception as error:
        record.pop('validation', None)
        record['failure'] = f'{type(error).__name__}: {error}'
        estimator = None
    record['seconds'] = round(perf_counter() - began, 3)
    return estimator


def fit_model(cls, spec, model_data, records, all_records, work_dir):
    fixed, fields, wide, local_field, local_steps = spec
    initial = initial_params(fixed, fields, wide)
    choices = set()
    best, best_estimator = None, None

    def try_fit(params, phase):
        nonlocal best, best_estimator
        key = json.dumps(params, sort_keys=True)
        if key in choices:
            return False
        choices.add(key)
        record = {'id': len(records) + 1, 'phase': phase, 'params': params}
        print(f'START {cls.__name__} {record["id"]} {phase} {params}', flush=True)
        estimator = fit_candidate(cls, params, model_data, record)
        records.append(record)
        save(work_dir, 'candidates.json', all_records)
        if estimator is None:
            print(f'FAILED {cls.__name__} {record["id"]} {record["failure"]}', flush=True)
        else:
            if best is None or ranking_key(record) > ranking_key(best):
                best, best_estimator = record, estimator
            val = record['validation']
            print(f'DONE {cls.__name__} {record["id"]} {record["seconds"]:.2f}s '
                  f'F1={val["f1"]} recall={val["recall"]} TP={val["tp"]} FP={val["fp"]}', flush=True)
        return True

    for params in initial:
        try_fit(params, 'wide')

    broad_successes = sorted((r for r in records if 'validation' in r), key=ranking_key, reverse=True)
    if not broad_successes:
        broad_successes = [{'params': initial[0]}]
    refined = 0
    for anchor in broad_successes:
        for params in neighbors(anchor['params'], local_field, local_steps):
            if try_fit(params, 'local'):
                refined += 1
            if refined == 3:
                return best, best_estimator
    return best, best_estimator


def run(work_dir):
    began = perf_counter()
    if (work_dir / 'results.json').exists():
        raise FileExistsError(f'Results already exist in {work_dir}. Prepare a new work directory.')
    metadata = json.loads((work_dir / 'data.json').read_text(encoding='utf-8'))
    features = np.load(work_dir / 'features.npy', mmap_mode='r')
    labels = np.load(work_dir / 'labels.npy')
    train_end = metadata['splits']['Train']['stop']
    validation_end = metadata['splits']['Validation']['stop']
    train, val = features[:train_end], features[train_end:validation_end]
    y_train, y_val = labels[:train_end], labels[train_end:validation_end]
    assert train.shape[1] == metadata['feature_count']
    assert np.count_nonzero(y_train) == metadata['splits']['Train']['defects']
    assert np.count_nonzero(y_val) == metadata['splits']['Validation']['defects']
    trees = (DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier)
    all_records, winners, bundles = {}, [], {}
    with threadpool_limits(limits=THREADS, user_api='openmp'), threadpool_limits(limits=4, user_api='blas'):
        print('Preparing zero-imputed sparse matrices for tree estimators', flush=True)
        tree_train = sparse_rows(train).tocsc()
        tree_val = sparse_rows(val)
        for cls, spec in SEARCH.items():
            name = cls.__name__
            records = all_records.setdefault(name, [])
            scaler = None
            if cls is LogisticRegression:
                print('Preparing sparse logistic matrices and Train-only scale', flush=True)
                fit_train, fit_val = sparse_rows(train, np.float64), tree_val.astype(np.float64)
                scaler = StandardScaler(with_mean=False, copy=False).fit(fit_train)
                fit_train, fit_val = scaler.transform(fit_train), scaler.transform(fit_val)
            elif cls in trees:
                fit_train, fit_val = tree_train, tree_val
            else:
                fit_train, fit_val = train, val
            best, model = fit_model(cls, spec, (fit_train, y_train, fit_val, y_val), records, all_records, work_dir)
            if best is not None:
                winners.append({'model': name, **best})
                bundles[name] = (model, scaler)
            del fit_train, fit_val, model, scaler
            gc.collect()

        winners.sort(key=ranking_key, reverse=True)
        previous_key, rank = None, None
        for index, winner in enumerate(winners, 1):
            key = ranking_key(winner)
            if key[0] < 0:
                winner['rank'] = None
                continue
            if key != previous_key:
                rank = index
                previous_key = key
            winner['rank'] = rank
        save(work_dir, 'selection.json', winners)
        print('Validation rankings finalized', [(row['rank'], row['model']) for row in winners], flush=True)

        for row in winners:
            if row['rank'] not in (1, 2):
                continue
            model, scaler = bundles[row['model']]
            test, y_test = features[validation_end:], labels[validation_end:]
            assert np.count_nonzero(y_test) == metadata['splits']['Test']['defects']
            try:
                if scaler is not None:
                    fit_test = scaler.transform(sparse_rows(test, np.float64))
                elif isinstance(model, trees):
                    fit_test = sparse_rows(test)
                else:
                    fit_test = test
                row['test'] = measure(model, fit_test, y_test)
                print(f'TEST {row["model"]} {row["test"]}', flush=True)
                del fit_test
            except Exception as error:
                row['test_failure'] = f'{type(error).__name__}: {error}'
                print(f'TEST FAILED {row["model"]} {row["test_failure"]}', flush=True)

    save(work_dir, 'results.json', {'data': metadata, 'models': winners, 'candidates': all_records,
                          'sklearn_version': sklearn.__version__, 'threshold': THRESHOLD,
                          'seconds': round(perf_counter() - began, 3)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', required=True, type=Path, help='Directory created by prepare_data.py')
    run(parser.parse_args().work_dir)
