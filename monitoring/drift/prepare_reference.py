"""Prepare a fixed L3-entry reference from the original Bosch Train CSV files."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


DATE_COLUMN = re.compile(r"(L[0-3]_S\d+)_D\d+")
MEASUREMENT_COLUMN = re.compile(r"(L[0-2]_S\d+)_F\d+")
CHUNK_SIZE = 4096


def group_columns(path, pattern):
    groups = defaultdict(list)
    for column in pd.read_csv(path, nrows=0).columns:
        match = pattern.fullmatch(column)
        if match:
            groups[match[1]].append(column)
    return groups


def sample_dates(path, stations, start, end, count, seed):
    date_columns = [column for fields in stations.values() for column in fields]
    l3_dates = [column for name, fields in stations.items() if name.startswith("L3_") for column in fields]
    if not l3_dates:
        raise ValueError("The date CSV contains no L3 station dates.")

    generator = np.random.default_rng(seed)
    sample = pd.DataFrame()
    with pd.read_csv(path, usecols=["Id", *date_columns], chunksize=CHUNK_SIZE) as reader:
        for dates in reader:
            stamps = dates[date_columns]
            cutoff = dates[l3_dates].min(axis=1)
            in_period = (stamps.min(axis=1) >= start) & (stamps.max(axis=1) < end) & cutoff.notna()
            eligible = dates.loc[in_period].copy()
            if eligible.empty:
                continue
            eligible["cutoff"] = cutoff[in_period]
            eligible["sample_order"] = generator.random(len(eligible))
            # Keep the lowest random scores in memory to sample across the entire period.
            sample = pd.concat([sample, eligible], ignore_index=True).nsmallest(count, "sample_order")

    if len(sample) != count:
        raise ValueError(f"Found {len(sample)} eligible parts in the selected period; need {count}.")
    if sample["Id"].duplicated().any():
        raise ValueError("The selected date rows contain duplicate part Ids.")
    return sample.drop(columns="sample_order").set_index("Id").sort_index()


def read_measurements(path, ids, columns):
    parts = []
    found = set()
    with pd.read_csv(path, usecols=["Id", *columns], chunksize=CHUNK_SIZE) as reader:
        for chunk in reader:
            matching = chunk[chunk["Id"].isin(ids)]
            if not matching.empty:
                parts.append(matching)
                found.update(matching["Id"])
            if len(found) == len(ids):
                break

    if len(found) != len(ids):
        raise ValueError(f"Numeric CSV is missing {len(ids) - len(found)} sampled part Ids.")
    return pd.concat(parts).set_index("Id", verify_integrity=True).reindex(ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", type=Path, required=True)
    parser.add_argument("--numeric", type=Path, required=True)
    parser.add_argument("--start", type=float, required=True, help="Inclusive lower bound of part start time")
    parser.add_argument("--end", type=float, required=True, help="Exclusive upper bound of part end time")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite([args.start, args.end]).all() or args.start >= args.end or args.count < 1:
        parser.error("Use finite --start < --end and a positive --count.")
    if args.output.exists():
        parser.error("Choose a new output path to preserve the existing reference.")

    date_stations = group_columns(args.dates, DATE_COLUMN)
    numeric_stations = group_columns(args.numeric, MEASUREMENT_COLUMN)
    if not numeric_stations or numeric_stations.keys() - date_stations.keys():
        raise ValueError("The numeric CSV must contain upstream stations with matching date columns.")
    dates = sample_dates(args.dates, date_stations, args.start, args.end, args.count, args.seed)
    columns = [column for fields in numeric_stations.values() for column in fields]
    reference = read_measurements(args.numeric, dates.index, columns)
    for station, fields in numeric_stations.items():
        # Match the replay contract: a station measurement is visible only when all
        # its date fields precede the first observed L3 timestamp for the part.
        before_l3 = dates[date_stations[station]].lt(dates["cutoff"], axis=0).all(axis=1)
        reference.loc[~before_l3, fields] = np.nan

    reference.index.name = "part_id"
    reference.attrs.update(checkpoint="l3_entry", start=args.start, end=args.end, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, prefix=".reference-", delete=False) as file:
        staged = Path(file.name)
    try:
        reference.to_parquet(staged)
        # Publish the completed reference atomically without replacing an existing one.
        os.link(staged, args.output)
    finally:
        staged.unlink()
    print(f"Saved {len(reference)} parts and {len(reference.columns)} measurement columns to {args.output}")


if __name__ == "__main__":
    main()
