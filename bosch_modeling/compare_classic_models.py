"""Fit three additional sklearn models on the original Bosch training split.

Run from the workspace with: python bosch_modeling/compare_classic_models.py
Inputs are the saved train features, split, labels and fitted original candidates.
This script opens no competition test files and keeps the original outputs intact.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from train_validate import SEED, log, metrics, threshold_mcc


BASE = Path(__file__).resolve().parent
BATCH = 24000
WORKERS = 8


def new_candidates():
    def tree_pipeline(estimator):
        return make_pipeline(SimpleImputer(strategy='constant', fill_value=-999, add_indicator=True), estimator)

    # Keep the same imputation and scaling as the corresponding original model families.
    return {
        'DecisionTree': tree_pipeline(DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=60, class_weight='balanced', random_state=SEED,
        )),
        'LogisticRegression': make_pipeline(
            SimpleImputer(strategy='constant', fill_value=0, add_indicator=True), StandardScaler(),
            LogisticRegression(C=.01, solver='lbfgs', max_iter=1200, tol=1e-3,
                               class_weight='balanced', random_state=SEED),
        ),
        'RandomForest': tree_pipeline(RandomForestClassifier(
            n_estimators=60, max_depth=16, min_samples_leaf=8, max_features='sqrt',
            bootstrap=True, max_samples=.5, class_weight='balanced', n_jobs=WORKERS, random_state=SEED,
        )),
    }


def make_matrix(raw, rows, columns):
    # Match the column-major layout used in the original benchmark so that
    # floating-point ties in the saved linear model are reproduced.
    matrix = np.empty((len(rows), len(columns)), dtype=np.float32, order='F')
    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        matrix[start:start + len(batch)] = raw[np.ix_(batch, columns)]
    return matrix


def positive_scores(model, x):
    positive = int(np.flatnonzero(model.classes_ == 1)[0])
    return model.predict_proba(x)[:, positive].copy()


def validate_checkpoint(artifact, metadata):
    if artifact['source_stats'] != metadata['source_stats'] or artifact['feature_names'] != metadata['feature_names']:
        raise ValueError('Saved model uses a different source or feature order.')


def run(source, out, resume=False):
    original = json.loads((source / 'results.json').read_text(encoding='utf-8'))
    metadata = original['metadata']
    raw = np.load(source / 'features.npy', mmap_mode='r', allow_pickle=False)
    y = np.load(source / 'y.npy', allow_pickle=False)
    split = np.load(source / 'split.npy', allow_pickle=False)
    columns = np.asarray(metadata['keep_indices'])
    rows = [np.flatnonzero(split == key) for key in (0, 1, 2)]
    for name, indices in zip(('train', 'validation', 'holdout'), rows, strict=True):
        expected = metadata['splits'][name]
        if len(indices) != expected['rows'] or int(y[indices].sum()) != expected['defects']:
            raise ValueError(f'{name} split differs from the original benchmark.')

    model_dir = out / 'candidate_models'
    model_dir.mkdir(parents=True, exist_ok=True)
    train, validation, holdout = rows
    x_train = make_matrix(raw, train, columns)
    x_val = make_matrix(raw, validation, columns)
    y_train, y_val = y[train], y[validation]
    names = list(original['validation_comparison'])
    additions = new_candidates()
    comparison = {}
    val_scores = {}
    log(f'Using original train split ({len(train):,} rows); {len(validation):,} validation rows')

    with threadpool_limits(limits=WORKERS):
        for name in [*names, *additions]:
            is_new = name in additions
            path = (model_dir if is_new else source / 'candidate_models') / f'{name}.joblib'
            if not is_new or (resume and path.is_file()):
                artifact = joblib.load(path)
                validate_checkpoint(artifact, metadata)
                model = artifact['model']
                if is_new and repr(model) != repr(additions[name]):
                    raise ValueError(f'{name} settings changed. Run again without --resume.')
                log(f'Loaded {name}')
            else:
                model = additions[name]
                log(f'Fitting {name}')
                started = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    model.fit(x_train, y_train)
                artifact = {
                    'model': model, 'feature_names': metadata['feature_names'], 'source_stats': metadata['source_stats'],
                    'warnings': list(dict.fromkeys(str(item.message) for item in caught)),
                    'fit_seconds': round(time.perf_counter() - started, 2),
                }
                temporary = path.with_suffix('.joblib.tmp')
                joblib.dump(artifact, temporary, compress=3)
                temporary.replace(path)

            val_probability = positive_scores(model, x_val)
            threshold = .5 if name == 'Dummy' else threshold_mcc(y_val, val_probability)[0]
            val_result = metrics(y_val, val_probability, threshold)
            if not is_new:
                previous = original['validation_comparison'][name]['validation']
                for key in ('ap', 'mcc', 'threshold', 'tn', 'fp', 'fn', 'tp'):
                    if not np.isclose(val_result[key], previous[key], rtol=1e-8, atol=1e-10):
                        raise ValueError(f'Could not reproduce {name} validation {key}.')
            val_scores[name] = val_probability
            comparison[name] = {
                'group': 'new' if is_new else 'original', 'validation': val_result,
                'fit_seconds': artifact.get('fit_seconds'), 'warnings': artifact.get('warnings', []),
                'classifier': type(model.steps[-1][1]).__name__ if hasattr(model, 'steps') else type(model).__name__,
            }
            log(f'{name}: validation MCC {val_result["mcc"]:.5f}, AP {val_result["ap"]:.5f}')
            del artifact, model

        del x_train, x_val, additions
        ranking = sorted(comparison, key=lambda name: -comparison[name]['validation']['mcc'])
        winner = ranking[0]
        log(f'Validation selected {winner}; all validation thresholds frozen')

        y_holdout = y[holdout]
        x_holdout = make_matrix(raw, holdout, columns)
        holdout_scores = {}
        for name in ranking:
            directory = model_dir if comparison[name]['group'] == 'new' else source / 'candidate_models'
            model = joblib.load(directory / f'{name}.joblib')['model']
            probability = positive_scores(model, x_holdout)
            threshold = comparison[name]['validation']['threshold']
            result = metrics(y_holdout, probability, threshold)
            comparison[name]['holdout'] = result
            holdout_scores[name] = probability
            if name == original['winner']:
                for key in ('mcc', 'ap', 'tn', 'fp', 'fn', 'tp'):
                    if not np.isclose(result[key], original['holdout'][key], rtol=1e-8, atol=1e-10):
                        raise ValueError(f'Could not reproduce original holdout {key}.')
            log(f'{name}: holdout MCC {result["mcc"]:.5f}, TP {result["tp"]:,}, FN {result["fn"]:,}, FP {result["fp"]:,}')
            if name == winner:
                bundle = {
                    'model': model, 'model_name': name, 'threshold': threshold, 'metadata': metadata,
                    'sklearn_version': sklearn.__version__,
                }
                joblib.dump(bundle, out / 'best_model.joblib', compress=3)
                ids = np.load(source / 'ids.npy', mmap_mode='r', allow_pickle=False)[holdout]
                pd.DataFrame({'Id': ids, 'Response': y_holdout, 'risk_score': probability,
                              'prediction': (probability >= threshold).astype(int)}).to_csv(
                                  out / 'holdout_predictions.csv', index=False)
            del model

    result = {
        'winner': winner, 'original_winner': original['winner'], 'ranking': ranking, 'comparison': comparison,
        'splits': metadata['splits'], 'excluded_rows': metadata['excluded_rows'], 'shared_features': len(columns),
        'boosting_features': len(metadata['boosting_keep_indices']), 'sklearn_version': sklearn.__version__,
        'selection_rule': 'Rank by validation MCC. Optimize threshold on validation only, except fixed Dummy baseline.',
        'holdout_note': 'The same previously reported holdout is reused for a comparable retrospective evaluation.',
    }
    (out / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    table = pd.DataFrame([
        {'model': name, 'group': comparison[name]['group'], 'split': phase, **comparison[name][phase]}
        for name in ranking for phase in ('validation', 'holdout')
    ])
    table.to_csv(out / 'model_comparison.csv', index=False, encoding='utf-8-sig')
    np.savez_compressed(out / 'comparison_scores.npz', validation_y=y_val, holdout_y=y_holdout,
                       **{f'validation_{name}': score for name, score in val_scores.items()},
                       **{f'holdout_{name}': score for name, score in holdout_scores.items()})
    log(f'Saved extended comparison to {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=BASE / 'results')
    parser.add_argument('--output', type=Path, default=BASE / 'extended_results')
    parser.add_argument('--resume', action='store_true', help='Reuse completed new candidates with the same settings.')
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error('Choose a separate output folder for the extended comparison.')
    run(args.source, args.output, args.resume)
