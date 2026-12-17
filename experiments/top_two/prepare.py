import hashlib
import json
from pathlib import Path
import time

import numpy as np
from numpy.lib.format import open_memmap


root = Path(__file__).resolve().parent
features = 968
batch = 8192
deadline = time.monotonic() + 8 * 60
while not (root / 'numeric.ready').exists():
    if time.monotonic() >= deadline:
        raise TimeoutError('Numeric CSV conversion did not finish.')
    time.sleep(2)

dates = np.memmap(root / 'train_dates.bin', mode='r',
                  dtype=[('id', '<i4'), ('latest', '<f8')])
values = np.memmap(root / 'train_values.bin', mode='r',
                   dtype=[('id', '<i4'), ('features', '<f4', (features,)), ('label', 'u1')])
ids = dates['id'].copy()
times = dates['latest'].copy()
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
for start in range(0, count, batch):
    stop = min(start + batch, count)
    block = values['features'][order[start:stop]]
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
