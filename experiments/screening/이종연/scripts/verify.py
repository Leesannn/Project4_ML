import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


ARCHIVE = Path(__file__).resolve().parents[4] / 'results' / 'screening' / '이종연'


def read(directory, name):
    return json.loads((directory / name).read_text(encoding='utf-8'))


def verify_split(work_dir):
    meta = read(work_dir, 'splits.json')
    original = np.load(work_dir / 'numeric-index.npz')
    dates = np.load(work_dir / 'date-index.npz')
    y, ids = original['extra'], original['ids']
    assert len(ids) == meta['source_rows']
    assert y.sum() == meta['source_positives']
    sorted_dates = np.argsort(dates['ids'])
    matching = sorted_dates[np.searchsorted(dates['ids'][sorted_dates], ids)]
    assert np.array_equal(ids, dates['ids'][matching])
    times = dates['extra'][matching]
    missing = np.isnan(times)
    assert missing.sum() == meta['excluded_rows']
    assert y[missing].sum() == meta['excluded_positives']
    sort_index = np.rec.fromarrays([times, ids], names=('time', 'id')).argsort()
    sorted_rows = sort_index[~missing[sort_index]]
    n = len(sorted_rows)
    splits = np.split(sorted_rows, [n * 3 // 5, n * 4 // 5])
    raw = np.memmap(work_dir / 'numeric.bin', mode='r', dtype=np.float32,
                    shape=(len(ids), meta['numeric_columns']))
    for (phase, summary), rows in zip(meta['splits'].items(), splits, strict=True):
        assert len(rows) == summary['rows']
        assert y[rows].sum() == summary['positives']
        assert times[rows[0]] == summary['start'] and times[rows[-1]] == summary['end']
        for stored, expected in (('ids', ids), ('times', times), ('y', y)):
            indexed = np.load(work_dir / f'{phase}-{stored}.npy')
            assert np.array_equal(indexed, expected[rows])
        sample = np.linspace(0, len(rows) - 1, 50, dtype=int)
        raw_values = raw[rows[sample]]
        stored_dense = np.load(work_dir / f'{phase}-dense.npy', mmap_mode='r')
        assert np.array_equal(stored_dense[sample], raw_values, equal_nan=True)
        pointers = np.load(work_dir / f'{phase}-pointers.npy', mmap_mode='r')
        values = np.memmap(work_dir / f'{phase}-values.bin', mode='r', dtype=np.float32)
        cols = np.memmap(work_dir / f'{phase}-columns.bin', mode='r', dtype=np.int32)
        assert len(cols) == len(values) == pointers[-1]
        for row, source in zip(sample, raw_values, strict=True):
            start, end = pointers[row:row + 2]
            mapped = np.zeros(raw.shape[1], dtype=np.float32)
            mapped[cols[start:end]] = values[start:end]
            assert np.array_equal(mapped, np.nan_to_num(source + 2, nan=0))
    print('Confirmed chronological Id order, exact split boundaries, labels, excluded rows, and sampled feature transforms.')


def independent_score(result, split):
    tp, fn, fp, tn = [result[key] for key in ['tp', 'fn', 'fp', 'tn']]
    assert tp + fn == split['positives'] and tp + fn + fp + tn == split['rows']
    for key, numerator, divisor in [('f1', 2*tp, 2*tp+fp+fn), ('recall', tp, tp+fn),
                                     ('precision', tp, tp+fp), ('fpr', fp, fp+tn)]:
        if divisor:
            assert result[key] == float(Fraction(numerator, divisor)) and key not in result['undefined']
        elif key == 'precision' and fn:
            assert result[key] == 0 and key not in result['undefined']
        else:
            assert result[key] is None and key in result['undefined']
    return Fraction(2*tp, 2*tp+fp+fn) if 2*tp+fp+fn else -1, Fraction(tp, tp+fn) if tp+fn else -1


def verify_results(directory):
    final = read(directory, 'final.json')
    locked = read(directory, 'locked-validation.json')
    assert final['validation_order'] == locked['validation_order']
    assert final['data'] == locked['data'] == read(directory, 'splits.json')
    validation, test = [final['data']['splits'][phase] for phase in ['validation', 'test']]
    keys = {}
    for key, model in final['models'].items():
        assert model['complete'] and model['threshold'] == .5
        assert len(model['trials']) == 5
        attempted = [json.dumps(trial['params'], sort_keys=True) for trial in model['trials']]
        assert len(set(attempted)) == len(attempted)
        result = {trial['attempt']: independent_score(trial['metrics'], validation)
                  for trial in model['trials'] if 'metrics' in trial}
        assert len(result) == 5 or all(trial.get('error') for trial in model['trials'] if 'metrics' not in trial)
        if result:
            best = max(result, key=result.__getitem__)
            assert best == model['best_attempt']
            assert model['validation'] == model['trials'][best - 1]['metrics']
            assert model['best_params']['random_state'] is None
            keys[key] = result[best]
        if model.get('rank', 99) <= 2:
            if 'test' in model:
                independent_score(model['test'], test)
            else:
                assert model.get('test_error')
        else:
            assert 'test' not in model and 'test_error' not in model
        assert {n: val for n, val in model.items() if n not in ('test', 'test_error')} == locked['models'][key]
    for key, order in keys.items():
        assert final['models'][key]['rank'] == 1 + sum(other > order for other in keys.values())
    assert [keys[k] for k in final['validation_order']] == sorted(keys.values(), reverse=True)
    print('Confirmed independent metric arithmetic, uniqueness of candidates, tie handling, locked rankings, and Test eligibility.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check saved metrics and ranks or reproduce the data split checks.')
    parser.add_argument('check', choices=['results', 'split'])
    parser.add_argument('directory', type=Path, nargs='?', default=ARCHIVE)
    args = parser.parse_args()
    if args.check == 'split':
        verify_split(args.directory)
    else:
        verify_results(args.directory)
