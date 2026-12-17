from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import gc
import json
import os
from pathlib import Path
import sys
import time
import warnings

import joblib
from joblib._parallel_backends import ThreadingBackend
import numpy as np
from scipy import sparse
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MaxAbsScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent
BATCH = 8192
THRESHOLD = 0.5
BROAD_COUNT = 3
REFINED_COUNT = 2
TOTAL = BROAD_COUNT + REFINED_COUNT
WORKERS = 6


class LocalThreadBackend(ThreadingBackend):
    """Run shared-memory jobs with standard Python threads."""

    def submit(self, function, callback=None):
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self._n_jobs)
        future = self._pool.submit(function)
        if callback is not None:
            future.add_done_callback(callback)
        return future

    def retrieve_result_callback(self, future):
        return future.result()

    def terminate(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None


joblib.register_parallel_backend('threading', LocalThreadBackend)


def write_json(path, value):
    pending = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    for retry in range(40):
        try:
            pending.replace(path)
            return
        except PermissionError:
            if retry == 39:
                raise
            time.sleep(0.10 + 0.015 * retry)


def read_json(path):
    return path.exists() and json.loads(path.read_text(encoding='utf-8'))


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


def phase_slice(splits, phase):
    return slice(splits[phase]['start'], splits[phase]['stop'])


def batches(matrix):
    for start in range(0, len(matrix), BATCH):
        yield start, matrix[start:start + BATCH]


def sparse_train(matrix):
    indptr = np.zeros(len(matrix) + 1, dtype=np.int32)
    for start, block in batches(matrix):
        indptr[start + 1:start + len(block) + 1] = np.count_nonzero(block, axis=1)
    np.cumsum(indptr, out=indptr)
    indices = np.empty(indptr[-1], dtype=np.int32)
    values = np.empty(indptr[-1], dtype=np.float64)
    for start, block in batches(matrix):
        part = sparse.csr_matrix(block)
        where = slice(indptr[start], indptr[start + len(block)])
        indices[where] = part.indices
        values[where] = part.data
    return sparse.csr_matrix((values, indices, indptr), shape=matrix.shape)


def describe_search(train_stats):
    ratio = (train_stats['count'] - train_stats['positive']) / train_stats['positive']
    light = {0: 1, 1: 3}
    moderate = {0: 1, 1: round(ratio ** 0.5)}
    return {
        'decision': (
            '결정나무', DecisionTreeClassifier, {},
            [
                dict(max_depth=7, min_samples_leaf=45, max_features=0.26, class_weight=None),
                dict(max_depth=9, min_samples_leaf=26, max_features=0.22, class_weight=light),
                dict(max_depth=10, min_samples_leaf=18, max_features=0.18, class_weight=moderate),
            ],
            'max_depth', (2, -2), 2,
        ),
        'forest': (
            '랜덤포레스트', RandomForestClassifier, dict(n_jobs=WORKERS, max_features='sqrt', bootstrap=True),
            [
                dict(n_estimators=18, max_depth=12, min_samples_leaf=25, max_samples=0.50, class_weight=None),
                dict(n_estimators=20, max_depth=14, min_samples_leaf=15, max_samples=0.48, class_weight=light),
                dict(n_estimators=20, max_depth=14, min_samples_leaf=10, max_samples=0.47, class_weight=moderate),
            ],
            'max_depth', (2, -2), 2,
        ),
        'logistic': (
            '로지스틱 회귀', LogisticRegression, dict(solver='lbfgs', max_iter=120, tol=0.0002),
            [
                dict(C=1.0, class_weight=None),
                dict(C=0.05, class_weight=light),
                dict(C=0.25, class_weight=moderate),
            ],
            'C', (2.0, 0.5), 0.001,
        ),
        'histogram': (
            '히스토그램 그래디언트 부스팅', HistGradientBoostingClassifier,
            dict(early_stopping=False, max_features=0.35, max_bins=31),
            [
                dict(max_iter=20, learning_rate=0.10, max_leaf_nodes=31, min_samples_leaf=35,
                     l2_regularization=0.0, class_weight=None),
                dict(max_iter=22, learning_rate=0.13, max_leaf_nodes=23, min_samples_leaf=35,
                     l2_regularization=0.5, class_weight=light),
                dict(max_iter=24, learning_rate=0.13, max_leaf_nodes=30, min_samples_leaf=25,
                     l2_regularization=0.5, class_weight=moderate),
            ],
            'max_iter', (5, -5), 8,
        ),
        'extra': (
            '엑스트라 트리', ExtraTreesClassifier, dict(n_jobs=WORKERS, max_features='sqrt'),
            [
                dict(n_estimators=20, max_depth=12, min_samples_leaf=28, bootstrap=False,
                     max_samples=None, class_weight=None),
                dict(n_estimators=24, max_depth=15, min_samples_leaf=18, bootstrap=True,
                     max_samples=0.52, class_weight=light),
                dict(n_estimators=26, max_depth=16, min_samples_leaf=12, bootstrap=True,
                     max_samples=0.52, class_weight=moderate),
            ],
            'max_depth', (2, -2), 2,
        ),
    }


def f1_key(score):
    numerator = 2 * score['tp']
    denominator = numerator + score['fp'] + score['fn']
    return Fraction(numerator, denominator) if denominator else None


def validation_key(score):
    f1 = f1_key(score)
    actual = score['tp'] + score['fn']
    recall = Fraction(score['tp'], actual) if actual else Fraction(-1)
    return f1 if f1 is not None else Fraction(-1), recall


def summarize_confusion(tp, fn, fp, tn):
    summary = dict(tp=tp, fn=fn, fp=fp, tn=tn)
    undefined = {}
    actual = tp + fn
    predicted = tp + fp
    actual_negative = fp + tn
    f1 = f1_key(summary)
    summary['f1'] = float(f1) if f1 is not None else None
    if f1 is None:
        undefined['f1'] = '실제 불량과 불량 예측이 모두 0건'
    summary['recall'] = tp / actual if actual else None
    if not actual:
        undefined['recall'] = '실제 불량이 0건'
    summary['precision'] = tp / predicted if predicted else 0.0 if actual else None
    if not predicted and not actual:
        undefined['precision'] = '불량 예측이 0건'
    summary['fpr'] = fp / actual_negative if actual_negative else None
    if not actual_negative:
        undefined['fpr'] = '실제 정상 제품이 0건'
    summary['undefined'] = undefined
    return summary


def collect_scores(model, features, labels, scaler):
    tp = fp = 0
    for start, block in batches(features):
        count = block.shape[0]
        if scaler is not None:
            block = scaler.transform(sparse.csr_matrix(block, dtype=np.float64))
        detected = model.predict_proba(block)[:, 1] >= THRESHOLD
        positive = labels[start:start + count] == 1
        tp += int(np.count_nonzero(detected & positive))
        fp += int(np.count_nonzero(detected & ~positive))
    positives = int(labels.sum())
    return summarize_confusion(tp, positives - tp, fp, len(labels) - positives - fp)


def prepare_features(key, features):
    if key == 'logistic':
        log('logistic: building sparse Train matrix and fitting Train scaler')
        values = sparse_train(features)
        scaler = MaxAbsScaler(copy=False)
        return scaler.fit_transform(values), scaler
    if key == 'histogram':
        path = ROOT / 'hist_train.npy'
        pending = ROOT / 'hist_train.partial.npy'
        if not path.exists():
            log('histogram: preparing column-major Train matrix')
            mapped = np.lib.format.open_memmap(pending, mode='w+', dtype=np.float64,
                                               shape=features.shape, fortran_order=True)
            for start, block in batches(features):
                mapped[start:start + len(block)] = block
            mapped.flush()
            del mapped
            pending.replace(path)
        return np.load(path, mmap_mode='r'), None
    return features, None


def decode_params(params):
    settings = params.copy()
    weight = settings['class_weight']
    if isinstance(weight, dict):
        settings['class_weight'] = {int(label): value for label, value in weight.items()}
    return settings


def signature(settings):
    return json.dumps(settings, sort_keys=True)


def refine(anchor, existing, direction, key):
    parameter, offsets, floor = direction
    weight = anchor['class_weight']
    previous = 1 if weight is None else weight[1]
    used = {signature(row) for row in existing}
    refined = []
    new_weight = 2 if previous == 1 else max(2, round(previous * 0.67))
    while new_weight == previous or signature({**anchor, 'class_weight': {0: 1, 1: new_weight}}) in used:
        new_weight += 1
    refined.append({**anchor, 'class_weight': {0: 1, 1: new_weight}})
    used.add(signature(refined[0]))

    original = anchor[parameter]
    for step in (*offsets, 3 if key == 'logistic' else 6):
        value = max(floor, original * step if key == 'logistic' else original + step)
        candidate = {**anchor, parameter: value}
        if signature(candidate) not in used:
            refined.append(candidate)
            break
    assert len(refined) == REFINED_COUNT
    return refined


def attempt(key, index, phase, params, estimator, result, matrix, target, splits, features, scaler):
    validation = phase_slice(splits, 'Validation')
    train = phase_slice(splits, 'Train')
    item = dict(candidate=index, phase=phase, params=params)
    limit = TOTAL + (phase == 'extended')
    log(f'{key} {index}/{limit} {phase} {params}')
    start = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter('always')
            model = estimator(**result['fixed'], **params).fit(features, target[train])
            assert list(model.classes_) == [0, 1]
            validation_score = collect_scores(model, matrix[validation], target[validation], scaler)
        winner = result['winner']
        if validation_score['f1'] is not None and (
                winner is None or validation_key(validation_score) > validation_key(winner['validation'])):
            artifact = f'{key}-{index}.joblib'
            joblib.dump((model, scaler), ROOT / artifact)
            result['winner'] = dict(candidate=index, validation=validation_score,
                                    full_params=model.get_params(deep=False), artifact=artifact)
        item['validation'] = validation_score
        item['warnings'] = list(dict.fromkeys(
            f'{warning.category.__name__}: {warning.message}' for warning in recorded))
    except Exception as error:
        item['error'] = f'{type(error).__name__}: {error}'
    item['seconds'] = round(time.perf_counter() - start, 2)
    result['attempts'].append(item)
    write_json(ROOT / f'{key}.json', result)
    log(f'{key} {index} {item.get("validation", item.get("error"))} ({item["seconds"]} s)')
    gc.collect()


def search(key, matrix, target, splits, grids):
    name, estimator, fixed, broad, *direction = grids[key]
    path = ROOT / f'{key}.json'
    result = read_json(path) or dict(model=name, estimator=estimator.__name__, fixed=fixed,
                                   attempts=[], winner=None, refinement=None, state='running')
    if result['state'] == 'complete':
        return
    features, scaler = prepare_features(key, matrix[phase_slice(splits, 'Train')])
    for index, params in enumerate(broad, start=1):
        if len(result['attempts']) < index:
            attempt(key, index, 'broad', params, estimator, result, matrix, target, splits, features, scaler)
    if result['refinement'] is None and result['winner'] is not None:
        best = result['winner']['candidate']
        refined = refine(broad[best - 1], broad, direction, key)
        result['refinement'] = dict(anchor=best, candidates=refined)
        write_json(path, result)
    if result['refinement'] is not None:
        for index, params in enumerate(result['refinement']['candidates'], start=BROAD_COUNT + 1):
            if len(result['attempts']) < index:
                attempt(key, index, 'local', decode_params(params), estimator, result,
                        matrix, target, splits, features, scaler)
    result['state'] = 'complete'
    write_json(path, result)


def check_upper_weight(key, matrix, target, splits, grids):
    path = ROOT / f'{key}.json'
    deadline = time.monotonic() + 30 * 60
    while True:
        result = read_json(path)
        if result and result['state'] == 'complete':
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Initial search not completed for {key}')
        time.sleep(3)

    extension = result.get('extension')
    if extension is None:
        winner = result['winner']
        if winner is None:
            params = None
        else:
            candidate = next(item for item in result['attempts'] if item['candidate'] == winner['candidate'])
            params = decode_params(candidate['params'])
        weight = params['class_weight'] if params is not None else None
        recall = winner['validation']['recall'] if winner is not None else None
        if isinstance(weight, dict) and weight[1] >= 8 and recall is not None and recall < 0.10:
            params['class_weight'] = {0: 1, 1: 2 * weight[1]}
            used = {signature(decode_params(item['params'])) for item in result['attempts']}
            if signature(params) not in used:
                extension = dict(state='planned', anchor=winner['candidate'], params=params)
        if extension is None:
            extension = dict(state='complete', anchor=None)
        result['extension'] = extension
        write_json(path, result)
    if extension['state'] == 'complete':
        return

    if not any(item['phase'] == 'extended' for item in result['attempts']):
        _, estimator, _, _, *_ = grids[key]
        features, scaler = prepare_features(key, matrix[phase_slice(splits, 'Train')])
        attempt(key, TOTAL + 1, 'extended', decode_params(extension['params']), estimator, result,
                matrix, target, splits, features, scaler)
    extension['state'] = 'complete'
    write_json(path, result)


def finalize(matrix, target, splits, grids):
    deadline = time.monotonic() + 22 * 60
    while True:
        models = [{'key': key, **read_json(ROOT / f'{key}.json')} for key in grids]
        if all(model.get('extension', {}).get('state') == 'complete' for model in models):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError('Extended Validation candidates did not finish')
        time.sleep(5)
    assert all(model['state'] == 'complete' for model in models)
    ranked = sorted((model for model in models if model['winner']),
                    key=lambda model: validation_key(model['winner']['validation']), reverse=True)
    previous = None
    for position, model in enumerate(ranked, start=1):
        score = validation_key(model['winner']['validation'])
        if score != previous:
            rank = position
            previous = score
        model['rank'] = rank
    ordered = ranked + [model for model in models if not model['winner']]
    write_json(ROOT / 'ranking.json', ordered)
    log('Validation rankings locked')
    test = phase_slice(splits, 'Test')
    for entry in ranked:
        if entry['rank'] <= 2:
            model, scaler = joblib.load(ROOT / entry['winner']['artifact'])
            entry['test'] = collect_scores(model, matrix[test], target[test], scaler)
            log(f'{entry["key"]} Test {entry["test"]}')
    write_json(ROOT / 'results.json', dict(models=ordered, threshold=THRESHOLD,
                                          sklearn=sklearn.__version__, primary='f1', tiebreak='recall',
                                          broad_count=BROAD_COUNT, refined_count=REFINED_COUNT))


if __name__ == '__main__':
    splits = read_json(ROOT / 'split.json')['splits']
    grids = describe_search(splits['Train'])
    matrix = np.load(ROOT / 'sorted_numeric.npy', mmap_mode='r')
    target = np.load(ROOT / 'response.npy', mmap_mode='r')
    for key in sys.argv[1:]:
        if key == 'finalize':
            finalize(matrix, target, splits, grids)
        elif key.startswith('extend-'):
            check_upper_weight(key.removeprefix('extend-'), matrix, target, splits, grids)
        else:
            search(key, matrix, target, splits, grids)
