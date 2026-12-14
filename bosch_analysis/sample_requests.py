"""Test parts for the replay and /predict, in the agreed request shape, from your own Kaggle data.

    python -m bosch_analysis.sample_requests --data-dir <folder with train_date.csv>

Team rule: data is not passed around, so every member runs this on their own
download. Only the original CSVs are needed: the test parts are fixed by Id in
analysis/sample_parts.json (Ids and case names only, no measurements), so
everyone gets the same requests.

--pick chooses those parts again (needs data/retrain/cache.npz and
data/analysis/checkpoints/): one part per case (main path good/defect, S32
good/defect, side path, L1 -> L2 -> L3, L0 -> L2 -> L3, starts in L3, never
reaches L3 middle), from validation fold 2, never from the final period.

For each part and served checkpoint it writes one request; one extra request
carries a record at the cutoff and must be rejected.
Request: {"part_id", "checkpoint", "cutoff", "records"}. records holds the
original column names known strictly before cutoff: dates before cutoff and
measurements of stations whose every date is before cutoff.
Output (never commit, it is Kaggle data): data/analysis/sample_requests/
    <case>__<checkpoint>.json   request body
    expected.json               case, label and the replay fields expected
"""

import argparse
import json
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd

from bosch_analysis.checkpoints import BUILT, OUT_DIR as CP_DIR, cutoffs, schema, station_times
from bosch_l3_baseline.train import original_csv, read_chunks

OUT = Path("data/analysis/sample_requests")
PARTS = Path("analysis/sample_parts.json")
SERVED = ("prior_line_end", "l3_entry", "l3_mid")  # checkpoints the API scores
TICK = 0.01  # dates are recorded every 0.01


def pick_cases():
    """Validation fold 2 evaluation parts, one per case."""
    from bosch_analysis.report import l3_path, line_route
    from bosch_retrain.common import FOLDS, SEED, load_cache

    seed = SEED
    data, names = load_cache()
    ids, labels, start = data["ids"], data["labels"], data["start"]
    route = line_route(data["process"], names["process"])
    del data
    with np.load(CP_DIR / "meta.npz") as meta:
        path = l3_path(meta["visited"], [str(s) for s in meta["stations"]])
    with np.load(CP_DIR / "l3_mid.npz") as block:
        mid_reached = block["reached"]
    _, lo, hi = next(f for f in FOLDS if f[0] == "fold2")
    fold2 = (start >= lo) & (start < hi)
    main = path == "주 경로"
    cases = {
        "main_good": fold2 & main & (labels == 0) & (route == "L0 → L3"),
        "main_defect": fold2 & main & (labels == 1) & (route == "L0 → L3"),
        "s32_defect": fold2 & (path == "주 경로+S32") & (labels == 1),
        "s32_good": fold2 & (path == "주 경로+S32") & (labels == 0),
        "side_good": fold2 & (path == "보조 경로") & (labels == 0),
        "l1_l2_defect": fold2 & (route == "L1 → L2 → L3") & (labels == 1),
        "l0_l2_defect": fold2 & (route == "L0 → L2 → L3") & (labels == 1),
        "starts_in_l3": fold2 & (route == "L3"),
        "no_l3_mid": fold2 & ~mid_reached,
    }
    rng = np.random.default_rng(seed)
    picked = {}
    for case, mask in cases.items():
        rows = np.flatnonzero(mask)
        if len(rows):
            row = int(rng.choice(rows))
            picked[int(ids[row])] = {"case": case, "label": int(labels[row]),
                                     "l3_path": str(path[row]), "line_route": str(route[row])}
    return picked


def read_parts(root, wanted):
    """Original date and numeric values (float64, as in the CSV) of the wanted Ids."""
    date_path, numeric_path = original_csv(root, "train_date.csv"), original_csv(root, "train_numeric.csv")
    date_groups, numeric_groups = schema(root)
    date_columns = [c for cols in date_groups.values() for c in cols]
    numeric_columns = [c for cols in numeric_groups.values() for c in cols]
    found = {}
    with (read_chunks(date_path, ["Id", *date_columns], "float64") as dreader,
          read_chunks(numeric_path, ["Id", *numeric_columns], "float64") as nreader):
        for dates, values in zip_longest(dreader, nreader):
            hit = dates["Id"].isin(wanted).to_numpy()
            if hit.any():
                for (_, d), (_, v) in zip(dates[hit].iterrows(), values[hit].iterrows()):
                    found[int(d["Id"])] = (d.drop("Id"), v.drop("Id"))
            if len(found) == len(wanted):
                break
    return found, date_groups, numeric_groups


def known_records(dates, values, date_groups, numeric_groups, cut):
    """Dates before cut, and measurements of stations whose every date is before cut."""
    records = {}
    for station, columns in date_groups.items():
        times = dates[columns]
        before = times < cut
        for column in columns:
            if before[column]:
                records[column] = round(float(times[column]), 2)
        if before.all():
            for column in numeric_groups.get(station, []):
                if not np.isnan(values[column]):
                    records[column] = float(values[column])
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--pick", action="store_true", help=f"choose the parts again and rewrite {PARTS}")
    args = parser.parse_args()
    if args.pick:
        parts = [{"part_id": k, **v} for k, v in pick_cases().items()]
        PARTS.write_text(json.dumps(parts, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    picked = {row["part_id"]: {k: v for k, v in row.items() if k != "part_id"}
              for row in json.loads(PARTS.read_text(encoding="utf-8"))}
    found, date_groups, numeric_groups = read_parts(args.data_dir, set(picked))
    stations = list(date_groups)
    OUT.mkdir(parents=True, exist_ok=True)
    expected = []
    for part_id, info in picked.items():
        dates, values = found[part_id]
        first = station_times(pd.DataFrame([dates.to_numpy(dtype=float)], columns=dates.index), date_groups)
        end = np.array([float(np.nanmax(dates.to_numpy()))])
        cuts = cutoffs(first, stations, end, tuple(cp for cp in BUILT if cp["name"] in ("l3_entry", "l3_mid")))
        l3_cut = float(cuts["l3_entry"][0][0])
        for name in SERVED:
            if name == "prior_line_end":
                # At this moment L3 entry is not known yet: the last L0~L2 record is.
                upstream = [dates[c] for s, cols in date_groups.items() if not s.startswith("L3_")
                            for c in cols if dates[c] < l3_cut]
                alert = round(max(upstream), 2) if upstream else None
                cut = round(alert + TICK, 2) if alert is not None else l3_cut
                reached = alert is not None
            else:
                cut_array, reached_array = cuts[name]
                cut, reached = round(float(cut_array[0]), 2), bool(reached_array[0])
                alert = cut
            records = known_records(dates, values, date_groups, numeric_groups, cut)
            request = {"part_id": part_id, "checkpoint": name, "cutoff": cut, "records": records}
            (OUT / f"{info['case']}__{name}.json").write_text(json.dumps(request, indent=1) + "\n",
                                                                 encoding="utf-8")
            remaining = sum(bool((dates[cols] >= cut).any()) for cols in date_groups.values())
            expected.append({
                **info, "part_id": part_id, "checkpoint": name, "cutoff": cut,
                "alert_time": alert if alert is not None else cut,
                "remaining_time": round(float(end[0]) - (alert if alert is not None else cut), 2),
                "remaining_stations": int(remaining), "reached": reached,
                "n_records": len(records), "expect": "accept",
            })
    # One request with a record exactly at the cutoff: the API must reject it.
    base = json.loads((OUT / "s32_defect__l3_mid.json").read_text(encoding="utf-8"))
    late_column = date_groups["L3_S33"][0]
    late = {**base, "records": {**base["records"], late_column: base["cutoff"]}}
    (OUT / "late_record__l3_mid.json").write_text(json.dumps(late, indent=1) + "\n", encoding="utf-8")
    expected.append({"case": "late_record", "part_id": base["part_id"], "checkpoint": "l3_mid",
                     "cutoff": base["cutoff"], "expect": "reject: a record is not before cutoff"})
    (OUT / "expected.json").write_text(json.dumps(expected, indent=1, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    print(f"{len(expected)} requests in {OUT}")
    for row in expected:
        print(json.dumps({k: row.get(k) for k in ("case", "checkpoint", "cutoff", "alert_time", "remaining_time",
                                                  "remaining_stations", "reached", "n_records", "expect")},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
