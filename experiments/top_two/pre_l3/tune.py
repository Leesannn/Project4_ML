import argparse
import gc
import json
from pathlib import Path
import sys
import time
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

EXPERIMENTS = Path(__file__).resolve().parents[2]
RUN_DIR = EXPERIMENTS.parent / 'data' / 'pre_l3'
sys.path.insert(0, str(EXPERIMENTS / 'screening' / '황유민'))
from search import summarize_confusion, validation_key, write_json


MODELS = {
    'hist': {
        'label': '히스토그램 그래디언트 부스팅',
        'estimator': HistGradientBoostingClassifier,
        'anchor': dict(class_weight={0: 1, 1: 10}, learning_rate=0.09, max_leaf_nodes=31,
                       min_samples_leaf=100, l2_regularization=0.3, max_iter=180),
        'broad': [
            dict(class_weight={0: 1, 1: 7}),
            dict(class_weight={0: 1, 1: 18}),
            dict(max_leaf_nodes=24, min_samples_leaf=120),
            dict(max_leaf_nodes=38, min_samples_leaf=80),
            dict(learning_rate=0.075, l2_regularization=0.6),
        ],
        'fixed': {},
    },
    'forest': {
        'label': '랜덤포레스트',
        'estimator': RandomForestClassifier,
        'anchor': dict(class_weight={0: 1, 1: 10}, max_depth=13, min_samples_leaf=17,
                       max_features=40, n_estimators=80),
        'broad': [
            dict(class_weight={0: 1, 1: 7}),
            dict(class_weight={0: 1, 1: 18}),
            dict(max_depth=11, min_samples_leaf=23, n_estimators=70),
            dict(max_depth=15, min_samples_leaf=13, n_estimators=70),
            dict(max_features='sqrt', n_estimators=70),
        ],
        'fixed': {'n_jobs': 8},
    },
}
THRESHOLD = 0.5
COUNT = 10
BATCH = 8192


def log(text):
    print(time.strftime('%H:%M:%S'), text, flush=True)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def absolute_weight(params):
    value = params['class_weight']
    return int(value.get(1, value.get('1')))


def normalize(params):
    return {**params, 'class_weight': {0: 1, 1: absolute_weight(params)}}


def signature(params):
    return json.dumps(normalize(params), sort_keys=True)


def local_candidates(key, anchor, previous):
    anchor = normalize(anchor)
    weight = absolute_weight(anchor)
    if key == 'hist':
        deltas = [
            [dict(class_weight={0: 1, 1: weight + max(2, weight // 3)}), dict(class_weight={0: 1, 1: weight + 1})],
            [dict(class_weight={0: 1, 1: weight - 2}), dict(class_weight={0: 1, 1: weight - 1})],
            [dict(max_leaf_nodes=anchor['max_leaf_nodes'] + 3,
                  min_samples_leaf=anchor['min_samples_leaf'] - 10),
             dict(max_leaf_nodes=anchor['max_leaf_nodes'] - 3)],
            [dict(learning_rate=round(anchor['learning_rate'] + 0.01, 3),
                  max_iter=anchor['max_iter'] - 20),
             dict(l2_regularization=anchor['l2_regularization'] + 0.2)],
        ]
    else:
        deltas = [
            [dict(class_weight={0: 1, 1: weight + max(2, weight // 3)}), dict(class_weight={0: 1, 1: weight + 1})],
            [dict(class_weight={0: 1, 1: weight - 2}), dict(class_weight={0: 1, 1: weight - 1})],
            [dict(max_depth=anchor['max_depth'] + 1,
                  min_samples_leaf=anchor['min_samples_leaf'] - 3),
             dict(max_depth=anchor['max_depth'] - 1)],
            [dict(n_estimators=anchor['n_estimators'] - 10),
             dict(n_estimators=anchor['n_estimators'] + 10)],
        ]
    used = {signature(params) for params in previous}
    selected = []
    for options in deltas:
        for change in options:
            params = {**anchor, **change}
            candidate = signature(params)
            if candidate not in used:
                used.add(candidate)
                selected.append(params)
                break
    assert len(selected) == 4
    return selected


def part(split, name):
    return slice(split[name]['start'], split[name]['stop'])


def prepared_train(key, features, fill):
    storage_name = 'hist_train_rows' if key == 'hist' else 'forest_train'
    target_path = RUN_DIR / f'{storage_name}.npy'
    if not target_path.exists():
        pending = RUN_DIR / f'{storage_name}.partial.npy'
        dtype = np.float64 if key == 'hist' else np.float32
        target = np.lib.format.open_memmap(pending, mode='w+', dtype=dtype, shape=features.shape,
                                           fortran_order=key == 'forest')
        for start in range(0, len(features), BATCH):
            block = features[start:start + BATCH]
            if key == 'forest':
                block = np.where(np.isnan(block), fill, block)
            target[start:start + len(block)] = block
        target.flush()
        del target
        pending.replace(target_path)
    return np.load(target_path, mmap_mode='r')


def evaluate(key, model, features, labels, fill):
    tp = fp = 0
    class_index = list(model.classes_).index(1)
    for start in range(0, len(features), BATCH):
        block = features[start:start + BATCH]
        if key == 'forest':
            block = np.where(np.isnan(block), fill, block)
        predicted = model.predict_proba(block)[:, class_index] >= THRESHOLD
        actual = labels[start:start + len(block)] == 1
        tp += int(np.count_nonzero(predicted & actual))
        fp += int(np.count_nonzero(predicted & ~actual))
    positives = int(labels.sum())
    return summarize_confusion(tp, positives - tp, fp, len(labels) - positives - fp)


def candidate_order(candidate):
    return (*validation_key(candidate['validation']), -candidate['id'])


def winner(rows):
    return max((candidate for candidate in rows if 'validation' in candidate
                and candidate['validation']['f1'] is not None), key=candidate_order, default=None)


def fit_candidate(key, entry, params, matrix, labels, fill, train, split, path):
    spec = MODELS[key]
    index = len(entry['attempts']) + 1
    params = normalize(params)
    phase = '기준' if index == 1 else '초기' if index <= 6 else '주변'
    item = dict(id=index, params=params, phase=phase)
    log(f"{key} {index}/{COUNT} {phase} {params}")
    start = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter('always')
            train_split = part(split, 'Train')
            validation = part(split, 'Validation')
            model = spec['estimator'](**spec['fixed'], **params).fit(train, labels[train_split])
            score = evaluate(key, model, matrix[validation], labels[validation], fill)
        old = winner(entry['attempts'])
        if score['f1'] is not None and (old is None or validation_key(score) > validation_key(old['validation'])):
            name = f'{key}-{index}.joblib'
            joblib.dump(model, RUN_DIR / name)
            item['artifact'] = name
            item['full_params'] = model.get_params(deep=False)
        if key == 'hist':
            item['fitted_iterations'] = int(model.n_iter_)
        item['validation'] = score
        item['warnings'] = list(dict.fromkeys(f'{warning.category.__name__}: {warning.message}'
                                             for warning in recorded))
        del model
    except Exception as error:
        item['error'] = f'{type(error).__name__}: {error}'
    item['seconds'] = round(time.perf_counter() - start, 2)
    entry['attempts'].append(item)
    write_json(path, entry)
    log(f'{key} {index} {item.get("validation", item.get("error"))} ({item["seconds"]} s)')
    gc.collect()


def search(key, matrix, labels, fill, split):
    family = MODELS[key]
    path = RUN_DIR / f'{key}.json'
    entry = read(path) if path.exists() else {
        'key': key, 'model': family['label'], 'estimator': family['estimator'].__name__,
        'state': 'running', 'attempts': [], 'refinement': None,
    }
    if entry['state'] == 'complete':
        return
    train = prepared_train(key, matrix[part(split, 'Train')], fill)
    candidates = [family['anchor'], *({**family['anchor'], **change} for change in family['broad'])]
    for index, params in enumerate(candidates, start=1):
        if len(entry['attempts']) < index:
            fit_candidate(key, entry, params, matrix, labels, fill, train, split, path)
    if entry['refinement'] is None:
        leader = winner(entry['attempts'])
        if leader is None:
            raise RuntimeError(f'No successful first-phase candidate for {key}')
        entry['refinement'] = dict(anchor=leader['id'],
                                   candidates=local_candidates(key, leader['params'], candidates))
        write_json(path, entry)
    candidates += entry['refinement']['candidates']
    assert len(candidates) == COUNT and len({signature(params) for params in candidates}) == COUNT
    for index, params in enumerate(candidates[6:], start=7):
        if len(entry['attempts']) < index:
            fit_candidate(key, entry, params, matrix, labels, fill, train, split, path)
    entry['state'] = 'complete'
    write_json(path, entry)


def place(items):
    ordered = sorted(items, key=candidate_order, reverse=True)
    previous = None
    for position, candidate in enumerate(ordered, start=1):
        score = validation_key(candidate['validation'])
        if score != previous:
            rank = position
            previous = score
        yield {**candidate, 'rank': rank}


def finish(matrix, labels, fill, split):
    families = [read(RUN_DIR / f'{key}.json') for key in MODELS]
    assert all(family['state'] == 'complete' for family in families)
    assert all(len(family['attempts']) == COUNT for family in families)
    combined = []
    for family in families:
        ranked = [item for item in family['attempts'] if 'validation' in item
                  and item['validation']['f1'] is not None]
        family['ranking'] = list(place(ranked))
        combined.extend({**item, 'model': family['model'], 'key': family['key'], 'model_rank': item['rank']}
                        for item in family['ranking'])
    combined = list(place(combined))
    payload = dict(families=families, combined=combined, threshold=THRESHOLD, sklearn=sklearn.__version__)
    write_json(RUN_DIR / 'validation_locked.json', payload)
    log('Validation ranking and winning settings locked')
    test = part(split, 'Test')
    for family in families:
        if not family['ranking']:
            continue
        candidate = family['ranking'][0]
        model = joblib.load(RUN_DIR / candidate['artifact'])
        family['test'] = evaluate(family['key'], model, matrix[test], labels[test], fill)
        log(f"{family['key']} Test {family['test']}")
    write_json(RUN_DIR / 'results.json', payload)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Tune and evaluate the two pre-L3 models.')
    parser.add_argument('stage', choices=('hist', 'forest', 'prepare-hist', 'finish'))
    parser.add_argument('--run-dir', type=Path, default=RUN_DIR)
    args = parser.parse_args()
    RUN_DIR = args.run_dir
    split = read(RUN_DIR / 'split.json')['splits']
    matrix = np.load(RUN_DIR / 'sorted_numeric.npy', mmap_mode='r')
    labels = np.load(RUN_DIR / 'response.npy', mmap_mode='r')
    fill = np.load(RUN_DIR / 'fill.npy')
    key = args.stage
    if key == 'prepare-hist':
        prepared_train('hist', matrix[part(split, 'Train')], fill)
    elif key == 'finish':
        finish(matrix, labels, fill, split)
    else:
        search(key, matrix, labels, fill, split)
