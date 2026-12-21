import gc
import json
import argparse
import time
import warnings
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from .make_splits import FILL


MODELS = {
    'dt': DecisionTreeClassifier,
    'rf': RandomForestClassifier,
    'lr': LogisticRegression,
    'hist': HistGradientBoostingClassifier,
    'extra': ExtraTreesClassifier,
}
OP_THREADS = {'dt': 1, 'rf': 4, 'lr': 1, 'hist': 5, 'extra': 4}
SPARSE_PREPROCESS = f'Sparse float32; constant-fill NaN with {FILL:g}, then subtract {FILL:g} from each column, so missing becomes zero.'
PREPROCESS = {name: SPARSE_PREPROCESS for name in MODELS}
PREPROCESS['lr'] += ' StandardScaler(with_mean=False) fitted on Train.'
PREPROCESS['hist'] = 'Dense float32; preserve NaN for native missing routing. Histograms and split rules fitted on Train. No scaling.'


def weight(value):
    return {0: 1, 1: value}


def broad_and_fixed(name):
    balanced = 'balanced'
    if name == 'dt':
        return {}, [
            dict(max_depth=12, min_samples_leaf=15, max_features=None, class_weight=None),
            dict(max_depth=16, min_samples_leaf=35, max_features=0.35, class_weight=balanced),
            dict(max_depth=19, min_samples_leaf=15, max_features=0.55, class_weight=weight(28)),
        ]
    if name == 'rf':
        return {'n_jobs': OP_THREADS[name], 'bootstrap': True}, [
            dict(n_estimators=18, max_depth=16, min_samples_leaf=3, max_features='sqrt', max_samples=0.55, class_weight=None),
            dict(n_estimators=20, max_depth=19, min_samples_leaf=10, max_features=0.055, max_samples=0.45, class_weight=balanced),
            dict(n_estimators=24, max_depth=20, min_samples_leaf=5, max_features=0.08, max_samples=0.45, class_weight=weight(32)),
        ]
    if name == 'lr':
        return {'solver': 'lbfgs', 'max_iter': 180, 'tol': 0.0001}, [
            dict(C=1.0, class_weight=None),
            dict(C=0.03, class_weight=balanced),
            dict(C=0.15, class_weight=weight(32)),
        ]
    if name == 'hist':
        return {'early_stopping': False}, [
            dict(max_iter=38, max_leaf_nodes=31, learning_rate=0.1, min_samples_leaf=25,
                 max_bins=63, max_features=0.75, l2_regularization=0.0, class_weight=None),
            dict(max_iter=38, max_leaf_nodes=23, learning_rate=0.12, min_samples_leaf=50,
                 max_bins=31, max_features=0.65, l2_regularization=0.5, class_weight=balanced),
            dict(max_iter=46, max_leaf_nodes=31, learning_rate=0.13, min_samples_leaf=35,
                 max_bins=63, max_features=0.75, l2_regularization=1.0, class_weight=weight(32)),
        ]
    return {'n_jobs': OP_THREADS[name], 'bootstrap': False}, [
        dict(n_estimators=18, max_depth=16, min_samples_leaf=3, max_features='sqrt', class_weight=None),
        dict(n_estimators=22, max_depth=20, min_samples_leaf=10, max_features=0.07, class_weight=balanced),
        dict(n_estimators=24, max_depth=22, min_samples_leaf=5, max_features=0.1, class_weight=weight(32)),
    ]


def score(model, x, y):
    pos_index = int(np.flatnonzero(model.classes_ == 1)[0])
    probability = model.predict_proba(x)[:, pos_index]
    if not np.isfinite(probability).all():
        raise ValueError('predict_proba produced a non-finite probability')
    predicted = probability >= 0.5
    actual = y == 1
    tp = int(np.count_nonzero(actual & predicted))
    fn = int(np.count_nonzero(actual & ~predicted))
    fp = int(np.count_nonzero(~actual & predicted))
    tn = int(np.count_nonzero(~actual & ~predicted))
    ratios = {'f1': (2 * tp, 2 * tp + fp + fn), 'recall': (tp, tp + fn),
              'precision': (tp, tp + fp), 'fpr': (fp, fp + tn)}
    reasons = {'f1': 'No actual or predicted defects', 'recall': 'No actual defects',
               'precision': 'No predicted defects and no actual defects', 'fpr': 'No actual non-defects'}
    result = {'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn, 'undefined': {}}
    for name, (num, den) in ratios.items():
        if den:
            result[name] = num / den
        elif name == 'precision' and fn:
            result[name] = 0.0
        else:
            result[name] = None
            result['undefined'][name] = reasons[name]
    return result


def ranking_key(result):
    tp, fp, fn = (result[name] for name in ('tp', 'fp', 'fn'))
    f1_den = 2 * tp + fp + fn
    recall_den = tp + fn
    return (Fraction(2 * tp, f1_den) if f1_den else Fraction(-1),
            Fraction(tp, recall_den) if recall_den else Fraction(-1))


def fingerprint(candidate):
    return json.dumps(candidate, sort_keys=True)


def local_candidate(name, broad, trial, local_index, seen, class_ratio):
    champion = trial['params'].copy() if trial else broad[-1].copy()
    current = champion['class_weight']
    base = class_ratio if current == 'balanced' else current[1] if current else 1
    recall = trial['metrics']['recall'] if trial else 0
    multipliers = (1.55, 0.68) if recall is None or recall < 0.25 else (0.68, 1.55)
    choices = [weight(6), weight(13)] if current is None else [weight(max(2, round(base * m))) for m in multipliers]
    if name == 'lr':
        geometry = [{'C': min(3.0, champion['C'] * 2.5)}, {'C': max(0.005, champion['C'] / 2.5)}]
    elif name == 'hist':
        geometry = [{'max_iter': champion['max_iter'] + 12},
                    {'max_leaf_nodes': max(15, champion['max_leaf_nodes'] - 4),
                     'min_samples_leaf': champion['min_samples_leaf'] + 10}]
    else:
        geometry = [{'max_depth': champion['max_depth'] + 3},
                    {'min_samples_leaf': max(2, (champion['min_samples_leaf'] + 1) // 2),
                     'max_depth': max(10, champion['max_depth'] - 2)}]
    changes = [dict(geometry[local_index], class_weight=choices[local_index]),
               {'class_weight': choices[local_index]}, geometry[local_index],
               {'class_weight': choices[1 - local_index]}, geometry[1 - local_index]]
    for change in changes:
        candidate = dict(champion, **change)
        if fingerprint(candidate) not in seen:
            return candidate
    raise RuntimeError('Exhausted local combinations')


def open_x(work_dir, name, phase, feature_count):
    if name == 'hist':
        return np.load(work_dir / f'{phase}-dense.npy', mmap_mode='r')
    data = np.memmap(work_dir / f'{phase}-values.bin', mode='r', dtype=np.float32)
    cols = np.memmap(work_dir / f'{phase}-columns.bin', mode='r', dtype=np.int32)
    ptr = np.load(work_dir / f'{phase}-pointers.npy', mmap_mode='r')
    return csr_matrix((data, cols, ptr), shape=(len(ptr) - 1, feature_count), copy=False)


def save_json(path, document):
    staged = path.with_suffix('.writing')
    staged.write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    staged.replace(path)


def search(work_dir, name):
    started = time.monotonic()
    feature_count = json.loads((work_dir / 'splits.json').read_text(encoding='utf-8'))['numeric_columns']
    y_train = np.load(work_dir / 'train-y.npy')
    y_valid = np.load(work_dir / 'validation-y.npy')
    print(f'{name}: opening Train and Validation ({len(y_train):,}, {len(y_valid):,})', flush=True)
    x_train = open_x(work_dir, name, 'train', feature_count)
    x_valid = open_x(work_dir, name, 'validation', feature_count)
    scaler = None
    if name == 'lr':
        scaler = StandardScaler(with_mean=False)
        x_train = scaler.fit_transform(x_train)
        x_valid = scaler.transform(x_valid)
    elif name != 'hist':
        x_train = x_train.tocsc()
        x_train.sort_indices()
    fixed, broad = broad_and_fixed(name)
    result = {'model': MODELS[name].__name__, 'preprocess': PREPROCESS[name], 'fixed': fixed,
              'version': sklearn.__version__, 'threshold': 0.5, 'trials': [], 'best_attempt': None}
    seen = set()
    best = None
    class_ratio = int(np.count_nonzero(y_train == 0)) / int(y_train.sum())
    with threadpool_limits(limits=OP_THREADS[name], user_api='openmp'), threadpool_limits(limits=1, user_api='blas'):
        for index in range(5):
            params = broad[index] if index < len(broad) else local_candidate(name, broad, best, index - len(broad), seen, class_ratio)
            key = fingerprint(params)
            if key in seen:
                raise RuntimeError('Duplicate candidate')
            seen.add(key)
            model = MODELS[name](**fixed, **params)
            trial = {'attempt': index + 1, 'stage': 'wide' if index < len(broad) else 'local', 'params': params}
            print(f'{name}: start #{index + 1} {params}', flush=True)
            tic = time.monotonic()
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    model.fit(x_train, y_train)
                    trial['metrics'] = score(model, x_valid, y_valid)
                trial['warnings'] = list(dict.fromkeys(f'{w.category.__name__}: {w.message}' for w in caught))
                metrics = trial['metrics']
                print(f'{name}: end #{index + 1} ({time.monotonic() - tic:.1f}s) {metrics}', flush=True)
                if best is None or ranking_key(metrics) > ranking_key(best['metrics']):
                    dest = work_dir / f'{name}-best.joblib'
                    temporary = dest.with_suffix('.writing')
                    joblib.dump({'model': model, 'scaler': scaler}, temporary)
                    temporary.replace(dest)
                    best = trial
                    result['best_attempt'] = index + 1
                    result['best_params'] = model.get_params(deep=False)
            except Exception as exc:
                trial.pop('metrics', None)
                trial['error'] = f'{type(exc).__name__}: {exc}'
                print(f'{name}: failed #{index + 1}: {trial["error"]}', flush=True)
            trial['seconds'] = time.monotonic() - tic
            result['trials'].append(trial)
            save_json(work_dir / f'{name}-trials.json', result)
            del model
            gc.collect()
    result['complete'] = True
    result['seconds'] = time.monotonic() - started
    save_json(work_dir / f'{name}-trials.json', result)
    print(f'{name}: complete, best #{result["best_attempt"]} in {result["seconds"]:.1f}s', flush=True)


def finalize(work_dir):
    results = {name: json.loads((work_dir / f'{name}-trials.json').read_text(encoding='utf-8')) for name in MODELS}
    winners = []
    for name, result in results.items():
        if not result.get('complete'):
            raise RuntimeError(f'{name} tuning is incomplete')
        if result['best_attempt'] is not None:
            candidate = result['trials'][result['best_attempt'] - 1]
            winners.append((name, ranking_key(candidate['metrics'])))
    winners.sort(key=lambda item: item[1], reverse=True)
    validation_order = []
    rank, previous = None, None
    for position, (name, key) in enumerate(winners, 1):
        if key != previous:
            rank, previous = position, key
        result = results[name]
        result['rank'] = rank
        result['validation'] = result['trials'][result['best_attempt'] - 1]['metrics']
        validation_order.append(name)
    summary = {'data': json.loads((work_dir / 'splits.json').read_text(encoding='utf-8')),
               'validation_order': validation_order, 'models': results}
    save_json(work_dir / 'locked-validation.json', summary)
    print(f'Validation rankings locked: {[(name, results[name]["rank"]) for name in validation_order]}', flush=True)
    y_test = np.load(work_dir / 'test-y.npy')
    for name in validation_order:
        result = results[name]
        if result['rank'] > 2:
            continue
        try:
            saved = joblib.load(work_dir / f'{name}-best.joblib')
            x_test = open_x(work_dir, name, 'test', summary['data']['numeric_columns'])
            if saved['scaler'] is not None:
                x_test = saved['scaler'].transform(x_test)
            with threadpool_limits(limits=max(1, OP_THREADS[name])):
                result['test'] = score(saved['model'], x_test, y_test)
            print(f'{name}: Test {result["test"]}', flush=True)
            del saved, x_test
        except Exception as exc:
            result['test_error'] = f'{type(exc).__name__}: {exc}'
            print(f'{name}: Test failed {result["test_error"]}', flush=True)
    save_json(work_dir / 'final.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fit one family or evaluate the Validation winners on Test.')
    parser.add_argument('model', choices=[*MODELS, 'final'])
    parser.add_argument('work_dir', type=Path)
    args = parser.parse_args()
    if args.model == 'final':
        finalize(args.work_dir)
    else:
        search(args.work_dir, args.model)
