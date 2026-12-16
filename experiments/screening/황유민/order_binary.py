import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap


root = Path(__file__).resolve().parent
features = 968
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

has_time = np.isfinite(times)
present = np.flatnonzero(has_time)
ordered = present[np.lexsort((ids[present], times[present]))]
count = len(ordered)
splits = [0, count * 3 // 5, count * 4 // 5, count]
output = open_memmap(root / 'sorted_numeric.npy', mode='w+', dtype=np.float32, shape=(count, features))
order = alignment[ordered]
for start in range(0, count, 8192):
    stop = min(start + 8192, count)
    output[start:stop] = values['features'][order[start:stop]]
    if start % (8192 * 32) == 0:
        print(f'Sorted {stop:,}/{count:,} rows', flush=True)
output.flush()
target = values['label'][order]
np.save(root / 'response.npy', target)

summary = {
    'input_rows': len(ids), 'valid_time_rows': count, 'feature_count': features,
    'missing_time_rows': len(ids) - count,
    'missing_time_positive': int(values['label'][alignment[~has_time]].sum()),
    'splits': {},
}
for index, name in enumerate(('Train', 'Validation', 'Test')):
    start, stop = splits[index:index + 2]
    summary['splits'][name] = {
        'start': start, 'stop': stop, 'count': stop - start,
        'positive': int(target[start:stop].sum()),
        'first': float(times[ordered[start]]), 'last': float(times[ordered[stop - 1]]),
        'ids_sha256': hashlib.sha256(ids[ordered[start:stop]].tobytes()).hexdigest(),
    }
(root / 'split.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2), flush=True)
