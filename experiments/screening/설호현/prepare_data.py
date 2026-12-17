"""Prepare the raw Bosch CSV files for the December 16 F1 comparison."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd


CHUNK = 8192
SPLITS = ('Train', 'Validation', 'Test')


def signature(file):
    info = file.stat()
    return {'file': str(file.resolve()), 'bytes': info.st_size, 'mtime_ns': info.st_mtime_ns}


def prepare(numeric, dates, work_dir):
    work_dir.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    source = {'numeric': signature(numeric), 'date': signature(dates)}
    metadata_path = work_dir / 'data.json'
    if metadata_path.exists():
        matching_source = json.loads(metadata_path.read_text(encoding='utf-8'))['source'] == source
        complete = all((work_dir / name).is_file() for name in ('features.npy', 'labels.npy'))
        if matching_source and complete:
            print('Prepared data verified against original file metadata.', flush=True)
            return
        raise FileExistsError(f'Existing preparation differs or is incomplete in {work_dir}. Use a new directory.')

    header = pd.read_csv(dates, nrows=0).columns
    if 'Id' not in header or len(header) < 2:
        raise ValueError('Date CSV must have Id and date columns')
    date_ids, max_dates = [], []
    for index, frame in enumerate(pd.read_csv(dates, dtype={column: 'int64' if column == 'Id' else 'float64'
                                                           for column in header}, chunksize=CHUNK)):
        date_ids.append(frame.pop('Id').to_numpy())
        max_dates.append(np.fmax.reduce(frame.to_numpy(copy=False), axis=1))
        if (index + 1) % 24 == 0:
            print(f'Date CSV: {(index + 1) * CHUNK:,} rows read', flush=True)
    date_ids, max_dates = np.concatenate(date_ids), np.concatenate(max_dates)
    join_order = np.argsort(date_ids)
    ordered_ids = date_ids[join_order]
    if np.any(np.diff(ordered_ids) <= 0) or np.isinf(max_dates).any():
        raise ValueError('Date CSV has duplicate Id or infinite timestamps')
    valid = np.flatnonzero(~np.isnan(max_dates))
    order = valid[np.lexsort((date_ids[valid], max_dates[valid]))]
    target_row = np.full(len(date_ids), -1, dtype=np.int64)
    target_row[order] = np.arange(len(order))
    target_row = target_row[join_order]
    seen = np.zeros(len(date_ids), dtype=bool)
    n = len(order)
    boundaries = (0, n * 60 // 100, n * 80 // 100, n)
    print(f'Date CSV complete: {len(date_ids):,} IDs, {len(date_ids) - n:,} missing dates', flush=True)

    header = pd.read_csv(numeric, nrows=0).columns
    if not {'Id', 'Response'} <= set(header):
        raise ValueError('Numeric CSV must have Id and Response')
    features = [column for column in header if column not in {'Id', 'Response'}]
    types = {column: 'float32' for column in features} | {'Id': 'int64', 'Response': 'int8'}
    x = np.lib.format.open_memmap(work_dir / 'features.npy', mode='w+', dtype=np.float32, shape=(n, len(features)))
    y = np.full(n, -1, dtype=np.int8)
    excluded_defects = 0
    numeric_rows = 0
    for index, frame in enumerate(pd.read_csv(numeric, dtype=types, chunksize=CHUNK)):
        ids = frame.pop('Id').to_numpy()
        labels = frame.pop('Response').to_numpy()
        if not np.isin(labels, (0, 1)).all():
            raise ValueError('Unexpected Response value')
        source_rows = np.searchsorted(ordered_ids, ids)
        if (np.any(source_rows >= len(ordered_ids)) or np.any(ordered_ids[source_rows] != ids)
                or np.any(seen[source_rows]) or len(np.unique(ids)) != len(ids)):
            raise ValueError('Mismatched or repeated Id in numeric CSV')
        seen[source_rows] = True
        positions = target_row[source_rows]
        include = positions >= 0
        values = np.array(frame.to_numpy(copy=False), dtype=np.float32, order='C', copy=True)
        if np.isinf(values).any():
            raise ValueError('Numeric CSV has infinite measurements')
        np.nan_to_num(values, copy=False, nan=0.0)
        x[positions[include]] = values[include]
        y[positions[include]] = labels[include]
        excluded_defects += int(labels[~include].sum())
        numeric_rows += len(frame)
        if (index + 1) % 24 == 0:
            print(f'Numeric CSV: {numeric_rows:,} rows read', flush=True)
    if not seen.all() or np.any(y < 0):
        raise ValueError('The files do not contain the same IDs')
    x.flush()
    del x
    np.save(work_dir / 'labels.npy', y)
    stats = {}
    for name, start, stop in zip(SPLITS, boundaries, boundaries[1:]):
        stats[name] = {'start': start, 'stop': stop, 'rows': stop - start, 'defects': int(y[start:stop].sum()),
                       'first_time': float(max_dates[order[start]]), 'last_time': float(max_dates[order[stop - 1]]),
                       'first_id': int(date_ids[order[start]]), 'last_id': int(date_ids[order[stop - 1]])}
    meta = {'source': source, 'original_rows': numeric_rows, 'excluded_rows': numeric_rows - n,
            'excluded_defects': excluded_defects, 'feature_count': len(features), 'splits': stats,
            'seconds': round(time.perf_counter() - began, 3)}
    temporary = metadata_path.with_suffix('.partial')
    temporary.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(metadata_path)
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--numeric', required=True, type=Path, help='Original train_numeric.csv')
    parser.add_argument('--dates', required=True, type=Path, help='Original train_date.csv')
    parser.add_argument('--work-dir', required=True, type=Path, help='Directory for matrices and split metadata')
    args = parser.parse_args()
    prepare(args.numeric, args.dates, args.work_dir)
