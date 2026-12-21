"""Test 구간 실제 부품으로 /predict 요청을 만든다 (l3_entry, l3_mid).
규칙(bosch_analysis/checkpoints.py 와 같음):
  l3_entry 시각 = L3 스테이션 날짜 중 가장 이른 값
  l3_mid  시각 = S33~S37·S43~S45·S47~S51 중 가장 이른 날짜 (도착한 부품만)
  records = 시각보다 이른 날짜 칸 + 모든 날짜가 시각보다 이른 스테이션의 측정값
출력: requests.jsonl (부품별 요청과 정답 Response)."""
import json, os, re, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc

D = Path(os.environ.get("SPLIT_DIR", "data/f1_model_compare"))  # 25_f1_prepare_split.py 출력
P = Path(os.environ.get("PARQUET_DIR", "data/parquet"))  # 원본 CSV를 parquet로 바꾼 폴더
out = Path(sys.argv[1]); n_each = int(sys.argv[2])
ids = np.load(D / "ids.npy"); y = np.load(D / "y.npy"); n = len(y); b = n * 4 // 5
rng = np.random.default_rng(0)
tid, ty = ids[b:], y[b:]
pick = np.concatenate([rng.choice(tid[ty == 1], n_each, replace=False), rng.choice(tid[ty == 0], n_each, replace=False)])
want = set(int(i) for i in pick)
flt = pc.field("Id").isin(list(want))
num = pq.read_table(P / "train_numeric.parquet", filters=flt).to_pandas().set_index("Id")
dat = pq.read_table(P / "train_date.parquet", filters=flt).to_pandas().set_index("Id")
st = lambda c: re.match(r"(L\d+_S\d+)", c).group(1)
date_cols = [c for c in dat.columns]
dst = {c: st(c) for c in date_cols}
MID = {f"L3_S{k}" for k in (33, 34, 35, 36, 37, 43, 44, 45, 47, 48, 49, 50, 51)}
rows = 0
with out.open("w") as f:
    for pid in pick:
        pid = int(pid); d = dat.loc[pid]; x = num.loc[pid]
        sd = {}
        for c in date_cols:
            v = d[c]
            if v == v: sd.setdefault(dst[c], []).append(float(v))
        l3 = [min(v) for s, v in sd.items() if s.startswith("L3_")]
        if not l3: continue
        mid = [min(v) for s, v in sd.items() if s in MID]
        for cp, cut in (("l3_entry", min(l3)), ("l3_mid", min(mid) if mid else None)):
            if cut is None: continue
            rec = {c: float(d[c]) for c in date_cols if d[c] == d[c] and d[c] < cut}
            done = {s for s, v in sd.items() if max(v) < cut}
            rec.update({c: float(x[c]) for c in num.columns if c != "Response" and x[c] == x[c] and st(c) in done})
            f.write(json.dumps({"label": int(x["Response"]), "request": {"part_id": pid, "checkpoint": cp, "cutoff": cut, "records": rec}}) + "\n")
            rows += 1
print("requests", rows)
