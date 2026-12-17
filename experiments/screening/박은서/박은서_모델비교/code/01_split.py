"""원본 두 파일만 읽어 Id로 연결하고 시간순 60:20:20 분할을 만든다."""
import sys, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore", message="All-NaN")
work = Path(__file__).resolve().parent
src = work.parent / "bosch-production-line-performance"
cache = Path(sys.argv[1]); cache.mkdir(parents=True, exist_ok=True)
t0 = time.time()
fd = src/"train_date.csv"/"train_date.csv"; fn = src/"train_numeric.csv"/"train_numeric.csv"

dcols = [c for c in pd.read_csv(fd, nrows=0).columns if c != "Id"]
ids, ts = [], []
for ch in pd.read_csv(fd, chunksize=50000, dtype={**{c: np.float64 for c in dcols}, "Id": np.int64}):
    ids.append(ch["Id"].to_numpy()); ts.append(np.nanmax(ch[dcols].to_numpy(), axis=1))
date = pd.Series(np.concatenate(ts), index=np.concatenate(ids))
print("date", date.shape, f"{time.time()-t0:.0f}s", flush=True)

feats = [c for c in pd.read_csv(fn, nrows=0).columns if c not in ("Id", "Response")]
Xs, ids, ys = [], [], []
for ch in pd.read_csv(fn, chunksize=50000, dtype={**{c: np.float32 for c in feats}, "Id": np.int64, "Response": np.int8}):
    Xs.append(ch[feats].to_numpy(np.float32)); ids.append(ch["Id"].to_numpy()); ys.append(ch["Response"].to_numpy())
ids = np.concatenate(ids); y = np.concatenate(ys)
print("numeric", len(ids), len(feats), f"{time.time()-t0:.0f}s", flush=True)
assert date.index.is_unique and len(np.unique(ids)) == len(ids)
assert set(np.unique(y)) <= {0, 1}
t = date.reindex(ids).to_numpy()
valid = np.isfinite(t)
info = dict(date_rows=len(date), numeric_rows=len(ids), id_unmatched=int((~np.isin(ids, date.index.to_numpy())).sum()),
            n_features=len(feats), total_defects=int(y.sum()),
            excluded_rows=int((~valid).sum()), excluded_defects=int(y[~valid].sum()))
order = np.lexsort((ids, t)); order = order[valid[order]]
n = len(order); a = n*60//100; b = n*80//100
X = np.concatenate(Xs); del Xs
info["used_rows"] = n; info["splits"] = {}
for name, ix in (("train", order[:a]), ("val", order[a:b]), ("test", order[b:])):
    np.save(cache/f"X_{name}.npy", X[ix]); np.save(cache/f"y_{name}.npy", y[ix])
    np.save(cache/f"id_{name}.npy", ids[ix]); np.save(cache/f"t_{name}.npy", t[ix])
    info["splits"][name] = dict(rows=len(ix), defects=int(y[ix].sum()), rate=float(y[ix].mean()),
                                t_min=float(t[ix].min()), t_max=float(t[ix].max()))
info["missing_rate"] = float(np.mean([np.isnan(X[i:i+50000]).mean() for i in range(0, len(X), 50000)]))
json.dump(feats, open(cache/"features.json", "w"))
json.dump(info, open(work/"split_info.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(info, indent=1), f"{time.time()-t0:.0f}s")
