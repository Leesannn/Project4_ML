import json
import time

import numpy as np
from scipy.sparse import csr_matrix
from numpy.lib.format import open_memmap

FILL = -2.0
PHASES = ('train', 'validation', 'test')


def make_split(raw, indices, phase, work_dir):
    start = time.monotonic()
    target, feature_count = len(indices), raw.shape[1]
    dense = open_memmap(work_dir / f'{phase}-dense.npy', mode='w+', dtype=np.float32,
                        shape=(target, feature_count), fortran_order=True)
    pointers = np.empty(target + 1, dtype=np.int32)
    pointers[0] = 0
    nonzeros = 0
    with (work_dir / f'{phase}-values.bin').open('wb') as values, (work_dir / f'{phase}-columns.bin').open('wb') as columns:
        for offset in range(0, target, 12000):
            chunk = np.array(raw[indices[offset:offset + 12000]], order='C', copy=True)
            dense[offset:offset + len(chunk)] = chunk
            chunk -= FILL
            np.nan_to_num(chunk, copy=False, nan=0.0)
            sparse = csr_matrix(chunk)
            sparse.data.tofile(values)
            sparse.indices.tofile(columns)
            pointers[offset + 1:offset + len(chunk) + 1] = sparse.indptr[1:] + nonzeros
            nonzeros += sparse.nnz
    dense.flush()
    np.save(work_dir / f'{phase}-pointers.npy', pointers)
    print(f'{phase}: prepared {target:,} ordered rows, {nonzeros:,} sparse values in {time.monotonic() - start:.1f}s', flush=True)


def make_splits(work_dir):
    numeric_meta = json.loads((work_dir / 'numeric.json').read_text(encoding='utf-8'))
    date_meta = json.loads((work_dir / 'date.json').read_text(encoding='utf-8'))
    ny = np.load(work_dir / 'numeric-index.npz')
    dt = np.load(work_dir / 'date-index.npz')
    ids, y = ny['ids'], ny['extra']
    date_ids, date_values = dt['ids'], dt['extra']
    date_order = np.argsort(date_ids)
    numeric_order = np.argsort(ids)
    if not np.array_equal(ids[numeric_order], date_ids[date_order]):
        raise ValueError('Id sets differ between numeric and date CSVs')
    time_key = np.empty(len(ids), dtype=np.float64)
    time_key[numeric_order] = date_values[date_order]
    missing = np.isnan(time_key)
    retained = np.flatnonzero(~missing)
    sort_order = np.lexsort((ids[retained], time_key[retained]))
    ordered = retained[sort_order]
    n = len(ordered)
    boundaries = (0, 3 * n // 5, 4 * n // 5, n)
    raw = np.memmap(work_dir / 'numeric.bin', mode='r', dtype=np.float32,
                    shape=(len(ids), len(numeric_meta['columns'])))
    meta = {'source_rows': len(y), 'source_positives': int(y.sum()),
            'numeric_columns': raw.shape[1], 'date_columns': len(date_meta['columns']),
            'excluded_rows': int(missing.sum()), 'excluded_positives': int(y[missing].sum()),
            'sources': [{key: value for key, value in source.items() if key != 'columns'}
                        for source in (numeric_meta, date_meta)],
            'splits': {}}
    for i, phase in enumerate(PHASES):
        ix = ordered[boundaries[i]:boundaries[i + 1]]
        ys = y[ix]
        meta['splits'][phase] = {'rows': len(ix), 'positives': int(ys.sum()),
                                 'start': float(time_key[ix[0]]), 'end': float(time_key[ix[-1]])}
        np.save(work_dir / f'{phase}-y.npy', ys)
        np.save(work_dir / f'{phase}-ids.npy', ids[ix])
        np.save(work_dir / f'{phase}-times.npy', time_key[ix])
    print(json.dumps(meta), flush=True)
    for i, phase in enumerate(PHASES):
        make_split(raw, ordered[boundaries[i]:boundaries[i + 1]], phase, work_dir)
    (work_dir / 'splits.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
