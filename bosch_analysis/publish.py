"""Log the D2~D5 results to MLflow experiment bosch-analysis, without retraining.

    set MLFLOW_TRACKING_URI=http://<team mlflow>   (PowerShell: $env:MLFLOW_TRACKING_URI = "...")
    python -m bosch_analysis.publish

Reads analysis/d2_checkpoint_runs.json, analysis/d4_reduction_table.json and the
D3/D5 tables and figures. One run per checkpoint x fold (D2), per fraction x
fold (D4) and one summary run (D3, D5). A run whose run_key tag already exists
in the experiment is skipped, so publishing twice does not duplicate runs.
Per-part scores and data are never uploaded.
"""

import argparse
import hashlib
import json
import os

from bosch_analysis.train_checkpoints import EXPERIMENT, RESULTS_DIR


def numeric(values):
    return {key: float(value) for key, value in values.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    args = parser.parse_args()
    if not args.tracking_uri:
        raise SystemExit("Set MLFLOW_TRACKING_URI (or --tracking-uri) to the team MLflow server")
    import mlflow

    mlflow.set_tracking_uri(args.tracking_uri)
    experiment = mlflow.set_experiment(EXPERIMENT)
    done = set()
    for run in mlflow.search_runs([experiment.experiment_id], output_format="list"):
        key = run.data.tags.get("run_key")
        if key:
            done.add(key)

    def log(run_key, run_name, tags, params, metrics, artifacts=()):
        if run_key in done:
            print(f"skip {run_key} (already logged)")
            return
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tags({**{k: str(v) for k, v in tags.items()}, "run_key": run_key})
            if params:
                mlflow.log_params(params)
            mlflow.log_metrics(numeric(metrics))
            for path in artifacts:
                mlflow.log_artifact(str(path))
        print(f"logged {run_key}")

    d2 = RESULTS_DIR / "d2_checkpoint_runs.json"
    if d2.is_file():
        for checkpoint, folds in json.loads(d2.read_text(encoding="utf-8")).items():
            for fold, run in folds.items():
                tags = run["tags"]
                log(f"D2:{checkpoint}:{fold}:{tags['candidate']}:{tags['git_commit']}", f"{checkpoint}_{fold}",
                    tags, run["params"], run["metrics"])

    d4 = RESULTS_DIR / "d4_reduction_table.json"
    if d4.is_file():
        for row in json.loads(d4.read_text(encoding="utf-8")):
            tags = row["tags"]
            fraction = int(row["good_fraction"] * 100)
            log(f"D4:{fraction}:{row['fold']}:{tags['candidate']}:{tags['git_commit']}",
                f"reduce_{fraction}_{row['fold']}", tags, {"good_fraction": row["good_fraction"]},
                {key: value for key, value in row.items() if key != "tags"})

    summary = RESULTS_DIR / "d3_summary.json"
    if summary.is_file():
        data = json.loads(summary.read_text(encoding="utf-8"))
        metrics = {}
        for name, row in data["checkpoints"].items():
            for key in ("recall_at_5_mean", "ci95_low", "ci95_high", "diff_vs_l3_entry",
                        "median_remaining_stations", "median_remaining_time", "precision_at_5"):
                metrics[f"{name}.{key}"] = row[key]
        artifacts = [*sorted(RESULTS_DIR.glob("d3_*.csv")), *sorted(RESULTS_DIR.glob("d4_*.csv")),
                     *sorted(RESULTS_DIR.glob("d5_*.csv")), summary,
                     *sorted((RESULTS_DIR / "figures").glob("*.png")), *sorted(RESULTS_DIR.glob("*.md"))]
        digest = hashlib.sha256(summary.read_bytes()).hexdigest()[:10]
        log(f"D3:summary:{digest}", "d3_d5_summary", {"owner": "seol", "task": "D3"}, {}, metrics, artifacts)


if __name__ == "__main__":
    main()
