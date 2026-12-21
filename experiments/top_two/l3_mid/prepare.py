"""L3 중간(l3_mid) 지점 학습 데이터 만들기.

L3 중간 지점 = 부품이 L3 주 경로 S33~S37 또는 보조 경로 S43~S51 중 한 곳에 처음 도착한 시각
(bosch_analysis/checkpoints.py 의 l3_mid 정의와 같음). 이 시각을 지점 시각(cutoff)으로 쓴다.

- 대상: 지점 스테이션에 날짜 기록이 있는 부품만.
- 입력: 측정값 968열(L0~L3, histgb-10-rf-09-handoff/schema/feature_columns.json 순서).
  스테이션의 마지막 날짜가 지점 시각보다 앞설 때만 그 스테이션 측정값을 쓰고, 나머지는 NaN
  (experiments/top_two/pre_l3/prepare.py 와 같은 규칙).
- 비교용: 같은 부품의 L3 진입 시점 입력(L0~L2 723열, L3 첫 기록 시각 기준으로 같은 규칙).
- 분할: 지점 시각, 부품 Id 순으로 정렬해 Train 60% / Validation 20% / Test 20%.

    python experiments/top_two/l3_mid/prepare.py --data-dir <train_numeric.csv·train_date.csv 폴더> --out data/l3_mid
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

REPO = Path(__file__).resolve().parents[3]
SCHEMA = REPO / "results/top_two/histgb-10-rf-09-handoff/schema/feature_columns.json"
ARRIVAL = ("L3_S33", "L3_S34", "L3_S35", "L3_S36", "L3_S37",
           "L3_S43", "L3_S44", "L3_S45", "L3_S47", "L3_S48", "L3_S49", "L3_S50", "L3_S51")
CHUNK = 100_000


def csv_path(root, name):
    path = Path(root) / name
    return path / name if path.is_dir() else path


def station(column):
    return "_".join(column.split("_")[:2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPO / "data" / "l3_mid")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    columns = json.loads(SCHEMA.read_text(encoding="utf-8"))["columns"]
    columns = [c["name"] if isinstance(c, dict) else c for c in columns]
    assert len(columns) == 968
    entry_columns = [c for c in columns if not c.startswith("L3_")]
    assert len(entry_columns) == 723
    date_header = pd.read_csv(csv_path(args.data_dir, "train_date.csv"), nrows=0).columns[1:]
    stations = list(dict.fromkeys(station(c) for c in date_header))
    date_station = np.array([stations.index(station(c)) for c in date_header])
    numeric_station = np.array([stations.index(station(c)) for c in columns])
    arrival = np.array([stations.index(s) for s in ARRIVAL if s in stations])
    l3 = np.array([i for i, s in enumerate(stations) if s.startswith("L3_")])
    up_mask = np.array([not c.startswith("L3_") for c in columns])

    dreader = pd.read_csv(csv_path(args.data_dir, "train_date.csv"), chunksize=CHUNK, dtype="float64")
    nreader = pd.read_csv(csv_path(args.data_dir, "train_numeric.csv"), chunksize=CHUNK,
                          usecols=["Id", *columns, "Response"], dtype="float32")
    keep = {"ids": [], "cut": [], "entry": [], "y": []}
    tmp = args.out / "chunks"
    tmp.mkdir(exist_ok=True)
    masked = {"l3_mid": 0, "l3_entry": 0}
    total = 0
    for dates, values in zip(dreader, nreader):
        ids = dates["Id"].to_numpy().astype(np.int64)
        if not np.array_equal(ids, values["Id"].to_numpy().astype(np.int64)):
            raise ValueError("date/numeric 행 순서가 다름")
        total += len(ids)
        d = dates[date_header].to_numpy()
        first = np.full((len(d), len(stations)), np.inf)
        last = np.full((len(d), len(stations)), -np.inf)
        for s in range(len(stations)):
            block = d[:, date_station == s]
            first[:, s] = np.nanmin(np.where(np.isnan(block), np.inf, block), axis=1)
            last[:, s] = np.nanmax(np.where(np.isnan(block), -np.inf, block), axis=1)
        cut = first[:, arrival].min(axis=1)
        entry = first[:, l3].min(axis=1)
        rows = np.isfinite(cut)
        if not rows.any():
            continue
        x = values[columns].to_numpy(dtype=np.float32)[rows]
        close = last[rows][:, numeric_station]
        observed = np.isfinite(x)
        blocked = ~np.isfinite(close) | (close >= cut[rows, None])
        masked["l3_mid"] += int((observed & blocked).sum())
        x[blocked] = np.nan
        xe = values[entry_columns].to_numpy(dtype=np.float32)[rows]
        close_e = close[:, up_mask]
        blocked_e = ~np.isfinite(close_e) | (close_e >= entry[rows, None])
        masked["l3_entry"] += int((np.isfinite(xe) & blocked_e).sum())
        xe[blocked_e] = np.nan
        keep["ids"].append(ids[rows]); keep["cut"].append(cut[rows]); keep["entry"].append(entry[rows])
        keep["y"].append(values["Response"].to_numpy()[rows].astype(np.uint8))
        index = len(keep["ids"]) - 1
        np.save(tmp / f"x_{index}.npy", x); np.save(tmp / f"xe_{index}.npy", xe)
        print(f"{total:,} 행 읽음, 대상 {sum(map(len, keep['ids'])):,}", flush=True)

    sizes = [len(part) for part in keep["ids"]]
    ids = np.concatenate(keep.pop("ids")); cut = np.concatenate(keep.pop("cut"))
    order = np.lexsort((ids, cut))
    ids, cut = ids[order], cut[order]
    entry = np.concatenate(keep.pop("entry"))[order]
    y = np.concatenate(keep.pop("y"))[order]
    np.save(args.out / "ids.npy", ids); np.save(args.out / "cutoff.npy", cut)
    np.save(args.out / "response.npy", y)
    # 정렬 순서대로 디스크에 바로 쓴다 (메모리에 두 벌을 올리지 않음)
    position = np.empty(len(order), dtype=np.int64)
    position[order] = np.arange(len(order))
    for prefix, name, width in (("x", "x_l3_mid.npy", len(columns)), ("xe", "x_l3_entry.npy", len(entry_columns))):
        out = open_memmap(args.out / name, mode="w+", dtype=np.float32, shape=(len(order), width))
        start = 0
        for index, size in enumerate(sizes):
            block = np.load(tmp / f"{prefix}_{index}.npy")
            out[position[start:start + size]] = block
            start += size
            (tmp / f"{prefix}_{index}.npy").unlink()
        out.flush()
        del out
    tmp.rmdir()

    n = len(ids)
    bounds = [0, n * 3 // 5, n * 4 // 5, n]
    summary = {
        "checkpoint": "l3_mid", "arrival_stations": list(ARRIVAL), "input_rows": total, "cohort_rows": n,
        "cohort_positive": int(y.sum()), "feature_count": len(columns), "masked_values": masked,
        "entry_before_cutoff": bool((entry <= cut).all()), "splits": {},
    }
    for i, name in enumerate(("Train", "Validation", "Test")):
        a, b = bounds[i], bounds[i + 1]
        summary["splits"][name] = dict(
            start=a, stop=b, count=b - a, positive=int(y[a:b].sum()),
            first=float(cut[a]), last=float(cut[b - 1]),
            ids_sha256=hashlib.sha256(ids[a:b].astype("<i4").tobytes()).hexdigest())
    (args.out / "split.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
