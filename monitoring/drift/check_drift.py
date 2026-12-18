"""Compare L3-entry measurements from a completed replay or a live feed window."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import file_digest
from html import escape
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from filelock import FileLock
import pandas as pd
import yaml

from prepare_reference import MEASUREMENT_COLUMN


def read_window(feed, checkpoint, size, previous):
    """Read a live feed window or, when size is None, a completed replay in full."""
    seen = set()
    rows = {}
    consumed = previous["window_number"] * size if previous else 0
    with feed.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if size is not None and not line.endswith("\n"):
                break
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError(f"Feed line {line_no}: expected a request object.")
            if event.get("checkpoint") != checkpoint:
                continue
            part = event.get("part_id")
            records = event.get("records")
            if type(part) is not int or part < 0 or not isinstance(records, dict):
                raise ValueError(f"Feed line {line_no}: expected part_id and a records object, including measurements.")
            if part in seen:
                continue
            seen.add(part)
            if len(seen) <= consumed:
                if len(seen) == consumed and part != previous["last_part_id"]:
                    raise ValueError("The feed order changed. Start a new output directory for a new feed.")
                continue
            rows[part] = records
            if size is not None and len(rows) == size:
                break
    if len(seen) < consumed:
        raise ValueError("The feed is shorter than the last completed window. Check the feed path.")
    return rows


def current_frame(rows, columns):
    mask = set(columns)
    result = {}
    for part, records in rows.items():
        measurements = {column: records[column] for column in mask.intersection(records)}
        for column, value in measurements.items():
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError(f"Part {part}, column {column}: measurements must be finite numbers or null.")
        result[part] = measurements
    return pd.DataFrame.from_dict(result, orient="index").reindex(index=list(rows), columns=columns).astype(float)


def evaluate(reference, current, settings):
    """Compare observed measurements and calculate missingness on the original frames."""
    ref_observed = reference.count()
    cur_observed = current.count()
    eligible = ref_observed.index[(ref_observed >= settings["min_observed_per_column"])
                                  & (cur_observed >= settings["min_observed_per_column"])].tolist()
    station = reference.columns.str.rsplit("_", n=1).str[0]
    ref_missing = reference.isna().mean().groupby(station).mean()
    cur_missing = current.isna().mean().groupby(station).mean()
    increases = ((cur_missing - ref_missing) * 100).round(8)
    stations = {
        name: {"reference_missing_rate": float(ref_missing[name]),
               "current_missing_rate": float(cur_missing[name]),
               "missing_increase_pp": float(increases[name]),
               "alert": bool(increases[name] >= settings["missing_increase_threshold_pp"])}
        for name in increases.index
    }

    snapshot = None
    count = 0
    if eligible:
        definition = DataDefinition(numerical_columns=eligible)
        current_data = Dataset.from_pandas(current[eligible], data_definition=definition)
        reference_data = Dataset.from_pandas(reference[eligible], data_definition=definition)
        preset = DataDriftPreset(
            columns=eligible, method="psi", threshold=settings["psi_threshold"],
            # Evidently uses an inclusive boundary. The team trigger is strictly above the limit.
            drift_share=math.nextafter(settings["drift_share_threshold"], math.inf),
        )
        snapshot = Report([preset]).run(current_data, reference_data)
        aggregate = next(item["value"] for item in snapshot.dict()["metrics"]
                         if item["metric_name"].startswith("DriftedColumnsCount("))
        count = int(aggregate["count"])

    drift_share = count / len(eligible) if eligible else None
    summary = {
        "status": "completed" if eligible else "insufficient_measurements",
        "n_compared_columns": len(eligible),
        "n_drifted_columns": count,
        "skipped_columns": sorted(set(reference.columns) - set(eligible)),
        "drift_share": drift_share,
        "drift_detected": drift_share is not None and drift_share > settings["drift_share_threshold"],
        "missing_rate_change": max(0.0, float(increases.max()) / 100),
        "missing_alert": any(result["alert"] for result in stations.values()),
        "missing_by_station": stations,
    }
    return snapshot, summary


def write_report(path, snapshot, summary):
    rows = []
    for station, result in summary["missing_by_station"].items():
        notice = "점검" if result["alert"] else "기준 이내"
        rows.append(f"<tr><th>{escape(station)}</th><td>{result['reference_missing_rate']:.2%}</td>"
                    f"<td>{result['current_missing_rate']:.2%}</td><td>{result['missing_increase_pp']:+.2f}%p</td>"
                    f"<td>{notice}</td></tr>")
    share = summary["drift_share"]
    result = f"변화 감지 열 {summary['n_drifted_columns']}/{summary['n_compared_columns']}개 ({share:.1%})" if share is not None else "분포를 비교할 관측값이 부족합니다."
    overview = f"""<section style="font:16px system-ui,sans-serif;max-width:960px;margin:32px auto;padding:16px">
      <h1>Bosch L3 진입 드리프트 · {escape(summary['window_id'])}</h1>
      <p>학습 기준 {summary['reference_parts']:,}건 · 검사 대상 {summary['n_parts']:,}건 · {result}</p>
      <h2>스테이션별 결측률</h2>
      <table cellpadding="8" style="border-collapse:collapse" border="1">
        <thead><tr><th>스테이션</th><th>학습 기준</th><th>검사 대상</th><th>증감</th><th>결과</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </section>"""
    if snapshot is None:
        report = '<!doctype html><html lang="ko"><meta charset="utf-8"><body>' + overview + "</body></html>"
    else:
        snapshot.save_html(str(path))
        report = path.read_text(encoding="utf-8")
        start = report.lower().find("<body")
        if start < 0:
            report = overview + report
        else:
            start = report.index(">", start) + 1
            report = report[:start] + overview + report[start:]
    path.write_text(report, encoding="utf-8")


@contextmanager
def staged_output(path):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", delete=False) as file:
        staged = Path(file.name)
    try:
        yield staged
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def save_json(path, data):
    with staged_output(path) as staged:
        staged.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(feed, reference_path, output, settings, run_id, *, whole_replay=False):
    checkpoint = settings["checkpoint"]
    size = None if whole_replay else settings["window_size"]
    latest = output / "latest_summary.json"
    previous = json.loads(latest.read_text(encoding="utf-8")) if latest.exists() else None
    if whole_replay and previous and previous.get("window_size") is not None:
        # Keep legacy window reports and evaluate the completed replay from the beginning.
        previous = None
    with reference_path.open("rb") as stream:
        reference_hash = file_digest(stream, "sha256").hexdigest()
    identity = {"checkpoint": checkpoint, "model_name": settings["model_name"],
                "window_size": size, "reference_sha256": reference_hash}
    if previous and any(previous.get(key) != value for key, value in identity.items()):
        raise ValueError("Comparison settings or reference changed. Use a new output directory.")
    if whole_replay and previous:
        return {"status": previous["status"], "window_id": previous["window_id"], "latest_summary": str(latest)}
    if run_id and previous and previous.get("run_id") == run_id:
        return {"status": previous["status"], "window_id": previous["window_id"]}

    number = previous["window_number"] + 1 if previous else 1
    window_id = f"{checkpoint}-full-replay" if whole_replay else f"{checkpoint}-{number:06d}"
    destination = output / "windows" / window_id
    history = destination / "summary.json"
    if history.exists():
        # Recover a completed window when the previous process stopped before publishing latest.
        summary = json.loads(history.read_text(encoding="utf-8"))
        if any(summary.get(key) != value for key, value in identity.items()):
            raise ValueError("The completed window does not match the current comparison settings.")
        save_json(latest, summary)
        return {"status": summary["status"], "window_id": window_id}

    rows = read_window(feed, checkpoint, size, previous)
    if whole_replay and not rows:
        return {"status": "no_l3_entries", "window_id": window_id, "received": 0}
    if size is not None and len(rows) < size:
        return {"status": "waiting", "window_id": window_id, "received": len(rows), "required": size}

    reference = pd.read_parquet(reference_path)
    if (reference.attrs.get("checkpoint") != checkpoint or len(reference) != settings["reference_parts"]
            or reference.index.has_duplicates or reference.columns.has_duplicates or reference.empty
            or not all(MEASUREMENT_COLUMN.fullmatch(column) for column in reference.columns)):
        raise ValueError("Invalid reference. Prepare a reference with the configured part count and matching L3 columns.")
    if set(rows).intersection(reference.index):
        raise ValueError("Current feed contains parts already in the reference. Use a separate replay time period.")
    current = current_frame(rows, reference.columns)
    snapshot, metrics = evaluate(reference, current, settings)
    summary = {
        **identity, **metrics,
        "window_id": window_id,
        "window_number": number,
        "n_parts": len(current),
        "reference_parts": len(reference),
        "last_part_id": next(reversed(rows)),
        "run_id": run_id,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "thresholds": {key: value for key, value in settings.items() if "threshold" in key},
    }
    destination.mkdir(parents=True, exist_ok=True)
    with staged_output(destination / "report.html") as staged:
        write_report(staged, snapshot, summary)
    save_json(history, summary)
    save_json(latest, summary)
    return {"status": summary["status"], "window_id": window_id, "latest_summary": str(latest)}


def latest_completed_replay(root: Path) -> Path | None:
    for folder in sorted(root.glob("????????_??????"), reverse=True):
        feed = folder / "replay.jsonl"
        summary = folder / "summary.json"
        if not feed.is_file() or not summary.is_file():
            continue
        try:
            datetime.strptime(folder.name, "%Y%m%d_%H%M%S")
            result = json.loads(summary.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            continue
        if isinstance(result, dict) and type(result.get("requests")) is int:
            return feed
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--feed", type=Path, help="Path to a single JSON Lines feed")
    source.add_argument("--replay-root", type=Path, help="Directory containing dated replay runs")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--run-id", default=os.getenv("BOSCH_DRIFT_RUN_ID"), help="Reuse the same ID when retrying a job")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    whole_replay = args.replay_root is not None
    max_observations = settings["reference_parts"]
    if not whole_replay:
        max_observations = min(max_observations, settings["window_size"])
    if (settings["checkpoint"] != "l3_entry"
            or not 1 <= settings["min_observed_per_column"] <= max_observations
            or not 0 < settings["psi_threshold"] or not 0 <= settings["drift_share_threshold"] < 1
            or not 0 < settings["missing_increase_threshold_pp"] <= 100):
        parser.error("Invalid drift configuration.")
    if whole_replay:
        args.feed = latest_completed_replay(args.replay_root)
        if args.feed is None:
            print(json.dumps({"status": "waiting_for_replay", "replay_root": str(args.replay_root)}))
            return
        args.output = args.output / "replay-runs" / args.feed.parent.name
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / ".check-drift.lock")):
        result = run(args.feed, args.reference, args.output, settings, args.run_id, whole_replay=whole_replay)
    if whole_replay:
        result["replay_file"] = str(args.feed)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
