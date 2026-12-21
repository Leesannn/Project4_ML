"""Prediction checkpoints and the features known at each one (D1, D2).

A checkpoint is the moment a part *arrives* somewhere: at its second line
(first line end) or at a set of L3 stations. Its cutoff time is the earliest
date recorded at the arrival stations. Only records strictly before the cutoff
are features, the same rule as the L3 entry baseline (bosch_l3_baseline/train.py):

* station dates: count, first and last offset of the dates before the cutoff;
* station measurements: kept only when every date column of that station is
  before the cutoff (missing and future dates have the same effect).

Line order before L3 (L3 cohort of the training CSV): L0 -> L3 67.7%,
L1 -> L2 -> L3 20.5%, L0 -> L2 -> L3 9.4%, L1 -> L3 1.8%. Each line itself takes
about 0.03 time units; the long time is the wait *between* lines.

L3 has two disjoint paths:
    main path (94.6%): S29 -> S30 -> (S31) -> (S32) -> S33 -> S34 -> S35|S36 -> S37
    side path ( 5.1%): S39 -> S40 -> S41 -> S43|S44 -> S45 -> S47 -> S48 -> S49|S50 -> S51

For L3 checkpoints the L0~L2 features are the L3 entry features in
data/retrain/cache.npz (only the L3 block changes). The first line end
checkpoint cuts L0~L2 too, so it stores its own L0~L2 block; the builder checks
that the same code at the L3 entry cutoff reproduces cache.npz exactly.

    python -m bosch_analysis.checkpoints --data-dir <folder with train_date.csv>

Writes data/analysis/checkpoints/<name>.npz, meta.npz and build_summary.json.
"""

import argparse
import json
import time
from itertools import zip_longest
from pathlib import Path

import numpy as np

from bosch_l3_baseline.train import group_columns, original_csv, read_chunks
from bosch_retrain.common import CACHE_FILE, NAMES_FILE

OUT_DIR = Path("data/analysis/checkpoints")
LINES = ("L0", "L1", "L2", "L3")
MAIN_PATH = ("L3_S29", "L3_S30", "L3_S31", "L3_S32", "L3_S33", "L3_S34", "L3_S35", "L3_S36", "L3_S37")
SIDE_PATH = ("L3_S39", "L3_S40", "L3_S41", "L3_S43", "L3_S44", "L3_S45", "L3_S47", "L3_S48",
             "L3_S49", "L3_S50", "L3_S51")

# arrival: "next_line" = first station of any line other than the part's first
# line; None = every L3 station (L3 entry); a tuple = those stations; "end" = no
# cutoff (reference upper bound). alert: when the alarm can be sent, at the
# arrival or right after the last record used. same_as: no own model, the
# scores of that checkpoint with a different alert time.
CHECKPOINTS = (
    {"name": "first_line_end", "label": "첫 라인 끝", "order": 0, "arrival": "next_line",
     "alert": "last_record", "own_upstream": True,
     "main_path": "L0 또는 L1을 마친 직후 (첫 라인 기록만)", "side_path": "같음"},
    {"name": "prior_line_end", "label": "L3 직전 라인 끝", "order": 1, "same_as": "l3_entry",
     "alert": "last_record",
     "main_path": "L0~L2 마지막 기록 직후 (L3 진입과 같은 정보)", "side_path": "같음"},
    {"name": "l3_entry", "label": "L3 진입", "order": 2, "arrival": None, "alert": "arrival",
     "main_path": "S29 도착", "side_path": "S39 도착"},
    {"name": "l3_mid", "label": "L3 중간", "order": 3, "alert": "arrival",
     "arrival": ("L3_S33", "L3_S34", "L3_S35", "L3_S36", "L3_S37",
                 "L3_S43", "L3_S44", "L3_S45", "L3_S47", "L3_S48", "L3_S49", "L3_S50", "L3_S51"),
     "main_path": "S33 도착 (S29~S32 기록 사용)", "side_path": "S43·S44 도착 (S39~S41 기록 사용)"},
    {"name": "line_end", "label": "공정 끝 (참고 상한)", "order": 4, "arrival": "end", "alert": "arrival",
     "main_path": "모든 기록", "side_path": "모든 기록"},
)
BUILT = tuple(cp for cp in CHECKPOINTS if "same_as" not in cp)
CHECKPOINT_NAMES = tuple(cp["name"] for cp in BUILT)


def schema(root):
    """Date and numeric columns grouped by station, in file order."""
    date_groups = group_columns(original_csv(root, "train_date.csv"), "D")
    numeric_groups = group_columns(original_csv(root, "train_numeric.csv"), "F")
    if numeric_groups.keys() - date_groups.keys():
        raise ValueError("A numeric station has no date columns")
    return date_groups, numeric_groups


def station_times(dates, date_groups):
    """Earliest date per station, inf when not visited, shape (parts, stations)."""
    return np.column_stack([
        np.nanmin(dates[columns].to_numpy(), axis=1, initial=np.inf) for columns in date_groups.values()
    ])


def l3_path(visited, stations):
    """Identify the route of each part from its visited L3 stations."""
    columns = {station: index for index, station in enumerate(stations)}
    on_main = visited[:, [columns[station] for station in MAIN_PATH if station in columns]].any(axis=1)
    on_side = visited[:, [columns[station] for station in SIDE_PATH if station in columns]].any(axis=1)
    main_only = on_main & ~on_side
    route = np.full(len(visited), "기타", dtype=object)
    route[main_only] = "주 경로"
    for station in ("L3_S31", "L3_S32"):
        if station in columns:
            route[main_only & visited[:, columns[station]]] = f"주 경로+{station.removeprefix('L3_')}"
    route[on_side & ~on_main] = "보조 경로"
    return route


def line_route(process, process_names):
    """Identify the lines visited before L3 from the station counts."""
    visited = {line: np.zeros(len(process), dtype=bool) for line in LINES[:3]}
    for index, name in enumerate(process_names):
        if name.endswith("_count"):
            visited[name[:2]] |= process[:, index] > 0
    route = np.full(len(process), "", dtype=object)
    for line, seen in visited.items():
        route = np.where(seen, route + line + " → ", route)
    return route + "L3"


def cutoffs(first_time, stations, end, checkpoints=BUILT):
    """Cutoff per checkpoint and whether the part reached its arrival stations."""
    line = np.array([station[:2] for station in stations])
    l3 = line == "L3"
    l3_entry = first_time[:, l3].min(axis=1)
    result = {}
    for cp in checkpoints:
        if cp["arrival"] == "end":
            cut = np.full(len(end), np.inf)
            reached = np.ones(len(end), dtype=bool)
        elif cp["arrival"] == "next_line":
            line_first = np.column_stack([
                first_time[:, line == name].min(axis=1) if (line == name).any() else np.full(len(end), np.inf)
                for name in LINES
            ])
            first_line = np.array(LINES)[np.argmin(line_first, axis=1)]
            other = line[None, :] != first_line[:, None]
            arrival = np.where(other, first_time, np.inf).min(axis=1)
            reached = np.isfinite(arrival) & (first_line != "L3")
            # Parts that start in L3 have nothing before L3: same as L3 entry.
            cut = np.where(reached, arrival, l3_entry)
        else:
            arrival_set = cp["arrival"] or [s for s in stations if s.startswith("L3_")]
            columns = [stations.index(s) for s in arrival_set if s in stations]
            arrival = first_time[:, columns].min(axis=1)  # inf = no arrival station visited
            reached = np.isfinite(arrival)
            # A part that never arrives is scored with everything before its last record.
            cut = np.where(reached, arrival, end)
        result[cp["name"]] = (cut, reached)
    return result


def station_block(dates, values, date_groups, numeric_groups, start, cut):
    """Process (count, first, last offset) and masked measurements before cut."""
    n = len(start)
    process = np.empty((n, 3 * len(date_groups)), dtype="float32")
    numeric_parts = []
    remaining_stations = np.zeros(n, dtype="int8")
    remaining_measurements = np.zeros(n, dtype="int16")
    last_record = np.full(n, -np.inf)
    audit = {"date_cells_kept": 0, "date_cells_after": 0, "numeric_kept": 0, "numeric_masked": 0}
    for index, (station, columns) in enumerate(date_groups.items()):
        times = dates[columns].to_numpy()
        prior = times < cut[:, None]
        later = times >= cut[:, None]
        counts = prior.sum(axis=1)
        first = np.min(times, axis=1, where=prior, initial=np.inf) - start
        station_last = np.max(times, axis=1, where=prior, initial=-np.inf)
        last_record = np.maximum(last_record, station_last)
        last = station_last - start
        first[counts == 0] = np.nan
        last[counts == 0] = np.nan
        process[:, 3 * index:3 * index + 3] = np.column_stack((counts, np.round(first, 2), np.round(last, 2)))
        remaining_stations += later.any(axis=1)
        audit["date_cells_kept"] += int(prior.sum())
        audit["date_cells_after"] += int(later.sum())
        names = numeric_groups.get(station, [])
        if names:
            block = values[names].to_numpy(copy=True)
            available = counts == times.shape[1]
            present = ~np.isnan(block)
            audit["numeric_kept"] += int((present & available[:, None]).sum())
            audit["numeric_masked"] += int((present & ~available[:, None]).sum())
            # Measurements still to come: the station has a date at or after the cutoff.
            remaining_measurements += (present & later.any(axis=1)[:, None]).sum(axis=1).astype("int16")
            block[~available] = np.nan
            numeric_parts.append(block)
    numeric = np.column_stack(numeric_parts) if numeric_parts else np.empty((n, 0), dtype="float32")
    return {"process": process, "numeric": numeric, "remaining_stations": remaining_stations,
            "remaining_measurements": remaining_measurements,
            "last_record": np.where(np.isinf(last_record), np.nan, last_record), "audit": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    began = time.perf_counter()

    with np.load(CACHE_FILE) as cache:
        cache_data = {key: cache[key] for key in ("ids", "end", "process", "numeric")}
    date_groups, numeric_groups = schema(args.data_dir)
    stations = list(date_groups)
    groups = {
        "up": ({s: c for s, c in date_groups.items() if not s.startswith("L3_")},
               {s: c for s, c in numeric_groups.items() if not s.startswith("L3_")}),
        "l3": ({s: c for s, c in date_groups.items() if s.startswith("L3_")},
               {s: c for s, c in numeric_groups.items() if s.startswith("L3_")}),
    }
    date_columns = [c for cols in date_groups.values() for c in cols]
    numeric_columns = [c for part in ("up", "l3") for s in groups[part][0]
                       for c in groups[part][1].get(s, [])]
    names = {part: {
        "process": [f"{s}_{stat}" for s in groups[part][0] for stat in ("count", "first_offset", "last_offset")],
        "numeric": [c for s in groups[part][0] for c in groups[part][1].get(s, [])],
    } for part in ("up", "l3")}

    cached_names = json.loads(NAMES_FILE.read_text(encoding="utf-8"))
    if cached_names != names["up"]:
        raise ValueError("L0~L2 feature names differ from data/retrain/feature_names.json")

    chunks = {cp["name"]: [] for cp in BUILT}
    meta = {"ids": [], "visited": []}
    audit = {cp["name"]: {"parts": 0, "reached": 0, "date_cells_kept": 0, "date_cells_after": 0,
                          "numeric_kept": 0, "numeric_masked": 0} for cp in BUILT}
    upstream_mismatch = 0
    offset = 0
    with (
        read_chunks(original_csv(args.data_dir, "train_date.csv"), ["Id", *date_columns], "float64") as dreader,
        read_chunks(original_csv(args.data_dir, "train_numeric.csv"), ["Id", *numeric_columns], "float32") as nreader,
    ):
        for dates, values in zip_longest(dreader, nreader):
            if dates is None or values is None or not np.array_equal(dates["Id"].to_numpy(), values["Id"].to_numpy()):
                raise ValueError("Date and numeric CSVs are not aligned")
            first_time = station_times(dates, date_groups)
            l3_columns = [i for i, s in enumerate(stations) if s.startswith("L3_")]
            eligible = np.isfinite(first_time[:, l3_columns]).any(axis=1)
            if not eligible.any():
                continue
            dates, values, first_time = dates[eligible], values[eligible], first_time[eligible]
            ids = dates["Id"].to_numpy()
            n = len(ids)
            rows = slice(offset, offset + n)
            if not np.array_equal(ids, cache_data["ids"][rows]):
                raise ValueError("L3 cohort Ids differ from data/retrain/cache.npz")
            start = dates[date_columns].min(axis=1).to_numpy()  # same as extract_features
            end = cache_data["end"][rows] / 100
            offset += n
            meta["ids"].append(ids)
            meta["visited"].append(np.isfinite(first_time[:, l3_columns]))
            for cp in BUILT:
                name = cp["name"]
                cut, reached = cutoffs(first_time, stations, end, (cp,))[name]
                up = station_block(dates, values, *groups["up"], start, cut)
                l3 = station_block(dates, values, *groups["l3"], start, cut)
                if name == "l3_entry":
                    # Same code at the L3 entry cutoff must give the cached baseline features.
                    upstream_mismatch += int((~np.isclose(up["process"], cache_data["process"][rows],
                                                          equal_nan=True, rtol=0, atol=1e-6)).sum())
                    upstream_mismatch += int((~np.isclose(up["numeric"], cache_data["numeric"][rows],
                                                          equal_nan=True, rtol=0, atol=0)).sum())
                last_record = np.fmax(up["last_record"], l3["last_record"])
                arrays = {
                    "l3_process": l3["process"], "l3_numeric": l3["numeric"],
                    "cutoff": np.where(np.isinf(cut), np.nan, cut), "reached": reached,
                    "remaining_stations": (up["remaining_stations"] + l3["remaining_stations"]).astype("int8"),
                    "remaining_measurements": (up["remaining_measurements"]
                                               + l3["remaining_measurements"]).astype("int16"),
                    "remaining_time": np.where(np.isinf(cut), 0.0, end - np.minimum(cut, end)).astype("float32"),
                    "last_record": last_record,
                    "remaining_time_last_record": (end - last_record).astype("float32"),
                }
                if cp.get("own_upstream"):
                    arrays["up_process"], arrays["up_numeric"] = up["process"], up["numeric"]
                chunks[name].append(arrays)
                audit[name]["parts"] += n
                audit[name]["reached"] += int(reached.sum())
                for part in (up, l3):
                    for key, value in part["audit"].items():
                        audit[name][key] += value
            print(f"{offset:,} parts", flush=True)
    if offset != len(cache_data["ids"]):
        raise ValueError(f"Read {offset} L3 parts, cache has {len(cache_data['ids'])}")
    if upstream_mismatch:
        raise AssertionError(f"{upstream_mismatch} L0~L2 cells differ from cache.npz at the L3 entry cutoff")
    del cache_data

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for stale in OUT_DIR.glob("*.npz"):
        stale.unlink()
    np.savez(OUT_DIR / "meta.npz", ids=np.concatenate(meta["ids"]),
             visited=np.concatenate(meta["visited"]), stations=np.array([s for s in stations if s.startswith("L3_")]))
    for name in list(chunks):
        arrays = {key: np.concatenate([part[key] for part in chunks[name]]) for key in chunks[name][0]}
        chunks[name] = None
        if name == "l3_entry" and np.nansum(arrays["l3_process"][:, 0::3]) != 0:
            raise AssertionError("Leak: an L3 date before L3 entry")
        np.savez(OUT_DIR / f"{name}.npz", **arrays)
        audit[name]["median_remaining_stations"] = float(np.median(arrays["remaining_stations"]))
        audit[name]["median_remaining_time"] = float(np.median(arrays["remaining_time"]))
        audit[name]["median_remaining_time_last_record"] = float(np.nanmedian(arrays["remaining_time_last_record"]))
    summary = {
        "checkpoints": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in cp.items()} for cp in CHECKPOINTS],
        "l3_process_names": names["l3"]["process"],
        "l3_numeric_names": names["l3"]["numeric"],
        "up_process_names": names["up"]["process"],
        "up_numeric_names": names["up"]["numeric"],
        "upstream_reproduces_cache_at_l3_entry": upstream_mismatch == 0,
        "audit": audit,
        "seconds": round(time.perf_counter() - began, 1),
    }
    (OUT_DIR / "build_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
