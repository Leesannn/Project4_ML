"""Read the original Bosch CSVs once, keep the L3 cohort features, check counts.

Writes data/retrain/cache.npz, feature_names.json and split_summary.json.
Features come from bosch_l3_baseline/train.py (L3 entry point, 87 process +
723 upstream numeric columns). Times are stored as int64 hundredths.

    python -m bosch_retrain.build_cache --data-dir <folder with train_date.csv>
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bosch_l3_baseline.train import extract_features
from bosch_retrain.common import (
    CACHE_DIR, CACHE_FILE, NAMES_FILE, SPLIT_SUMMARY_FILE, count_check,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()

    began = time.perf_counter()
    (ids, labels, start, end, process, numeric), process_names, numeric_names, audit = (
        extract_features(args.data_dir)
    )
    checks = count_check(labels, start, end)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE_FILE, ids=ids, labels=labels, start=start, end=end,
        process=process, numeric=numeric,
    )
    NAMES_FILE.write_text(
        json.dumps({"process": process_names, "numeric": numeric_names}) + "\n", encoding="utf-8",
    )
    summary = {
        "time_unit": "hundredths (1356.08 -> 135608)",
        "n_process_features": len(process_names),
        "n_numeric_features": len(numeric_names),
        "source_audit": audit,
        "count_check": checks,
        "seconds": round(time.perf_counter() - began, 1),
    }
    SPLIT_SUMMARY_FILE.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))
    if not checks["all_ok"]:
        raise SystemExit("Count check FAILED: do not train until the counts match the guide.")
    print(f"Count check passed. Wrote {CACHE_FILE}")


if __name__ == "__main__":
    main()
