"""Expose the latest completed Evidently report as Prometheus gauges."""

from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path


DRIFT_ROOT = Path("/shared/drift")
REPORT_FIELDS = {
    "reference_parts": "Part count in the training reference.",
    "n_parts": "L3-entry parts in the latest replay check.",
    "n_compared_columns": "Sensor columns included in the distribution check.",
    "n_drifted_columns": "Compared sensor columns with drift.",
    "drift_share": "Fraction of compared columns with drift.",
    "drift_detected": "Whether the report triggered a distribution drift alert.",
    "missing_alert": "Whether any station triggered a missing-measurement alert.",
    "missing_rate_change": "Largest increase in station missing rate as a fraction.",
}


def latest_report(root: Path) -> tuple[float, dict] | None:
    paths = [root / "latest_summary.json"]
    paths.extend(root.glob("replay-runs/*/latest_summary.json"))
    paths.extend(root.glob("airflow-runs/*/replay-runs/*/latest_summary.json"))

    reports = []
    for path in paths:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(report, dict) or report.get("status") not in {"completed", "insufficient_measurements"}:
                continue
            checked_at = datetime.fromisoformat(report["checked_at"])
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if checked_at.tzinfo is not None:
            reports.append((checked_at.timestamp(), report))
    return max(reports, key=lambda item: item[0], default=None)


def gauge(key: str, help_text: str, value: float | int | bool) -> str:
    name = f"bosch_evidently_{key}"
    number = int(value) if isinstance(value, bool) else value
    return f"# HELP {name} {help_text}\n# TYPE {name} gauge\n{name} {number}\n"


def metrics(root: Path) -> str:
    latest = latest_report(root)
    exported = [gauge("report_available", "Whether a completed check summary is available.", latest is not None)]
    if latest is None:
        return "".join(exported)

    checked_at, report = latest
    exported.append(gauge("last_check_timestamp_seconds", "Unix timestamp of the latest check.", checked_at))

    # Reports with too few observations still carry the missing-rate results.
    for key, help_text in REPORT_FIELDS.items():
        value = report.get(key)
        if value is None or (key == "drift_detected" and report.get("drift_share") is None):
            continue
        exported.append(gauge(key, help_text, value))
    station_results = report.get("missing_by_station", {})
    missing_count = sum(station["alert"] for station in station_results.values())
    exported.append(gauge("missing_alert_stations", "Number of stations with a missing-measurement alert.", missing_count))
    return "".join(exported)


class MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/healthz":
            self.send_response(200)
            self.end_headers()
        elif self.path == "/metrics":
            body = metrics(DRIFT_ROOT).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        if self.path not in {"/healthz", "/metrics"}:
            super().log_message(format, *args)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 9108), MetricsHandler).serve_forever()
