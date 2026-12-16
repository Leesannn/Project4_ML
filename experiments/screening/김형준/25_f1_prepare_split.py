"""원본 train_numeric.csv + train_date.csv 에서 시간순 60:20:20 분할을 새로 만든다.
- 기준 시각 = 각 제품(Id)의 날짜 열 중 결측이 아닌 가장 늦은 값
- 기준 시각이 없는 행은 제외(행 수·불량 수 기록)
- (기준 시각, Id) 오름차순 정렬 -> 앞 60% Train, 다음 20% Validation, 마지막 20% Test
출력: results/f1_model_compare/ 아래 X.npy(float32, NaN 유지), y.npy, ids.npy, t.npy, split_summary.json
"""
import json, time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv

ROOT = Path(__file__).resolve().parents[3]          # 레포 최상위
RAW = ROOT / "data/raw"
OUT = ROOT / "results/screening/김형준"
OUT.mkdir(parents=True, exist_ok=True)
BLOCK = 64 << 20


def stream(path, types):
    return pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=BLOCK),
                          convert_options=pacsv.ConvertOptions(column_types=types))


def batch_matrix(batch, cols):
    return np.column_stack([batch.column(c).to_numpy(zero_copy_only=False).astype(np.float32) for c in cols])


def read_date_max():
    hdr = (RAW / "train_date.csv").open().readline().strip().split(",")
    dcols = hdr[1:]
    types = {"Id": pa.int64(), **{c: pa.float32() for c in dcols}}
    ids, tmax = [], []
    for b in stream(RAW / "train_date.csv", types):
        ids.append(b.column("Id").to_numpy())
        m = batch_matrix(b, dcols)
        with np.errstate(all="ignore"):
            allnan = np.isnan(m).all(1)
            mx = np.where(allnan, np.nan, np.nanmax(np.where(np.isnan(m), -np.inf, m), axis=1))
        tmax.append(mx.astype(np.float64))
    return np.concatenate(ids), np.concatenate(tmax), len(dcols)


def read_numeric():
    hdr = (RAW / "train_numeric.csv").open().readline().strip().split(",")
    fcols = [c for c in hdr if c not in ("Id", "Response")]
    types = {"Id": pa.int64(), "Response": pa.int8(), **{c: pa.float32() for c in fcols}}
    ids, ys, xs = [], [], []
    for b in stream(RAW / "train_numeric.csv", types):
        ids.append(b.column("Id").to_numpy())
        ys.append(b.column("Response").to_numpy())
        xs.append(batch_matrix(b, fcols))
    return np.concatenate(ids), np.concatenate(ys), np.concatenate(xs), fcols


def main():
    t0 = time.time()
    did, tmax, n_dcols = read_date_max()
    print(f"date read {len(did)} rows {time.time()-t0:.0f}s", flush=True)
    nid, y, X, fcols = read_numeric()
    print(f"numeric read {X.shape} {time.time()-t0:.0f}s", flush=True)
    assert len(np.unique(nid)) == len(nid) and len(np.unique(did)) == len(did)

    # Id 로 연결 (numeric 기준, date 에 없는 Id 는 기준 시각 없음으로 처리)
    order_d = np.argsort(did)
    pos = np.searchsorted(did[order_d], nid)
    pos[pos >= len(did)] = 0
    matched = did[order_d][pos] == nid
    t = np.full(len(nid), np.nan)
    t[matched] = tmax[order_d][pos[matched]]

    no_time = np.isnan(t)
    excluded = {"rows": int(no_time.sum()), "defects": int(y[no_time].sum()),
                "ids_missing_in_date_file": int((~matched).sum())}
    keep = ~no_time
    nid, y, X, t = nid[keep], y[keep], X[keep], t[keep]
    o = np.lexsort((nid, t))                       # 1순위 t, 2순위 Id
    nid, y, X, t = nid[o], y[o], X[o], t[o]
    n = len(nid); c1 = int(n * 0.6); c2 = int(n * 0.8)

    parts = {}
    for name, sl in [("Train", slice(0, c1)), ("Validation", slice(c1, c2)), ("Test", slice(c2, n))]:
        yy = y[sl]
        parts[name] = {"rows": int(len(yy)), "defects": int(yy.sum()), "defect_rate": float(yy.mean()),
                       "time_min": float(t[sl][0]), "time_max": float(t[sl][-1])}
    summary = {"source_rows_numeric": int(keep.size), "source_rows_date": int(len(did)),
               "date_columns": n_dcols, "feature_columns": len(fcols), "excluded_no_time": excluded,
               "used_rows": n, "cuts": [c1, c2], "parts": parts}
    np.save(OUT / "X.npy", X); np.save(OUT / "y.npy", y); np.save(OUT / "ids.npy", nid); np.save(OUT / "t.npy", t)
    (OUT / "feature_names.json").write_text(json.dumps(fcols))
    (OUT / "split_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1), f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
