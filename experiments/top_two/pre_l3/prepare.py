import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from numpy.lib.format import open_memmap


repo = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser(description='Prepare the time-ordered pre-L3 dataset.')
parser.add_argument('--numeric', type=Path, required=True, help='Original train_numeric.csv, used for column order')
parser.add_argument('--run-dir', type=Path, default=repo / 'data' / 'pre_l3',
                    help='Directory containing date.bin and numeric.bin and receiving the prepared arrays')
args = parser.parse_args()
root = args.run_dir
features = 723
batch = 8192
deadline = time.monotonic() + 12 * 60
while not all((root / f'{key}.ready').exists() for key in ('date', 'numeric')):
    if time.monotonic() >= deadline:
        raise TimeoutError('Raw CSV conversion did not finish.')
    time.sleep(2)

with args.numeric.open(encoding='utf-8') as handle:
    columns = [name for name in handle.readline().strip().split(',')
               if name.startswith(('L0_', 'L1_', 'L2_'))]
assert len(columns) == features
station = np.array([int(name.split('_')[1][1:]) for name in columns])

dates = np.memmap(root / 'date.bin', mode='r',
                  dtype=[('id', '<i4'), ('entry', '<f8'), ('station_end', '<f8', (29,))])
values = np.memmap(root / 'numeric.bin', mode='r',
                   dtype=[('id', '<i4'), ('features', '<f4', (features,)), ('label', 'u1')])
ids = dates['id'].copy()
times = dates['entry'].copy()
assert len(ids) == len(values) and len(np.unique(ids)) == len(ids)
assert np.isin(values['label'], [0, 1]).all()
if np.array_equal(ids, values['id']):
    alignment = np.arange(len(ids))
else:
    numeric_order = np.argsort(values['id'])
    aligned = np.searchsorted(values['id'][numeric_order], ids)
    alignment = numeric_order[aligned]
    assert np.array_equal(values['id'][alignment], ids)

present = np.flatnonzero(np.isfinite(times))
ordered = present[np.lexsort((ids[present], times[present]))]
count = len(ordered)
bounds = [0, count * 3 // 5, count * 4 // 5, count]
order = alignment[ordered]
target = values['label'][order]
np.save(root / 'response.npy', target)
matrix = open_memmap(root / 'sorted_numeric.npy', mode='w+', dtype=np.float32, shape=(count, features))
minimum = np.full(features, np.inf, dtype=np.float32)
masked_counts = {'missing': 0, 'equal': 0, 'later': 0}
rows_with_no_features = 0
masked_rows = 0
for start in range(0, count, batch):
    stop = min(start + batch, count)
    source_ids = ordered[start:stop]
    block = values['features'][order[start:stop]]
    observed = np.isfinite(block)
    close = dates['station_end'][source_ids][:, station]
    cutoff = times[source_ids, None]
    missing = ~np.isfinite(close)
    masked_counts['missing'] += int(np.count_nonzero(observed & missing))
    masked_counts['equal'] += int(np.count_nonzero(observed & (close == cutoff)))
    masked_counts['later'] += int(np.count_nonzero(observed & (close > cutoff)))
    blocked = missing | (close >= cutoff)
    masked_rows += int(np.count_nonzero((observed & blocked).any(axis=1)))
    block[blocked] = np.nan
    rows_with_no_features += int(np.count_nonzero(~np.isfinite(block).any(axis=1)))
    matrix[start:stop] = block
    if start < bounds[1]:
        train_block = block[:min(stop, bounds[1]) - start]
        minimum = np.fmin(minimum, np.fmin.reduce(train_block, axis=0))
matrix.flush()
del matrix
np.save(root / 'fill.npy', np.where(np.isfinite(minimum), minimum - 1, -1))

summary = {
    'input_rows': len(ids), 'valid_time_rows': count, 'feature_count': features,
    'missing_time_rows': len(ids) - count,
    'missing_time_positive': int(values['label'][alignment[~np.isfinite(times)]].sum()),
    'missing_train_columns': int(np.count_nonzero(~np.isfinite(minimum))),
    'masked_values': masked_counts, 'masked_rows': masked_rows,
    'rows_with_no_features': rows_with_no_features,
    'splits': {},
}
for index, name in enumerate(('Train', 'Validation', 'Test')):
    start, stop = bounds[index:index + 2]
    summary['splits'][name] = dict(
        start=start, stop=stop, count=stop - start, positive=int(target[start:stop].sum()),
        first=float(times[ordered[start]]), last=float(times[ordered[stop - 1]]),
        ids_sha256=hashlib.sha256(ids[ordered[start:stop]].tobytes()).hexdigest())
pending = root / 'split.tmp'
pending.write_text(json.dumps(summary, indent=2), encoding='utf-8')
pending.replace(root / 'split.json')
print(json.dumps(summary, indent=2), flush=True)
