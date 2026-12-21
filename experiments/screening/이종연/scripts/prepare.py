import csv
import json
import time

import numpy as np
import pandas as pd


def prepare(kind, source, work_dir):
    name = f'train_{kind}.csv'
    with source.open(newline='', encoding='utf-8-sig') as stream:
        names = next(csv.reader(stream))
    assert len(names) == len(set(names)) and names[0] == 'Id'
    start = time.monotonic()
    if kind == 'date':
        values = [name for name in names if name != 'Id']
        dtypes = dict.fromkeys(values, np.float64)
    else:
        values = [name for name in names if name not in ('Id', 'Response')]
        dtypes = dict.fromkeys(values, np.float32)
        dtypes['Response'] = np.int8
    dtypes['Id'] = np.int64
    ids, extra = [], []
    with (work_dir / f'{kind}.bin').open('wb') as data:
        for index, chunk in enumerate(pd.read_csv(source, chunksize=16000, dtype=dtypes)):
            ids.append(chunk.pop('Id').to_numpy())
            if kind == 'date':
                dates = chunk.to_numpy(copy=False)
                if np.isinf(dates).any():
                    raise ValueError('Date values contain infinity')
                extra.append(np.fmax.reduce(dates, axis=1))
            else:
                extra.append(chunk.pop('Response').to_numpy())
                block = chunk.to_numpy(copy=False)
                if np.isinf(block).any():
                    raise ValueError('Numeric values contain infinity')
                block.tofile(data)
            if index % 12 == 11:
                print(f'{kind}: {(index + 1) * 16000:,} rows ({time.monotonic() - start:.1f}s)', flush=True)
    ids = np.concatenate(ids)
    extra = np.concatenate(extra)
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f'Duplicate Id in {name}')
    if kind == 'numeric' and not np.isin(extra, [0, 1]).all():
        raise ValueError('Response contains values outside {0, 1}')
    np.savez(work_dir / f'{kind}-index.npz', ids=ids, extra=extra)
    info = {'file': name, 'bytes': source.stat().st_size, 'rows': len(ids), 'columns': values}
    (work_dir / f'{kind}.json').write_text(json.dumps(info), encoding='utf-8')
    print(f'{kind}: completed {len(ids):,} rows in {time.monotonic() - start:.1f}s', flush=True)
