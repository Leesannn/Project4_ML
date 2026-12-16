"""D3 and D5 tables from the D2 scores: checkpoint results, cost benefit, path cases.

    python -m bosch_analysis.report

Reads data/analysis/scores/<checkpoint>_<fold>.npz and data/analysis/checkpoints/.
Writes analysis/d3_*.csv, analysis/d5_*.csv, analysis/d3_summary.json and
analysis/figures/*.png (bosch_analysis.publish logs them to MLflow).
Only validation folds 1 and 2 are used.

"Alert time" is when the alarm can be sent: at the arrival for L3 checkpoints,
right after the last record used for first line end and L3 prior line end.
Remaining time is from the alert time to the part's last record (final test).
"""

import argparse
import csv
import json

import numpy as np

from bosch_analysis.checkpoints import BUILT, CHECKPOINTS, MAIN_PATH, OUT_DIR as CP_DIR, SIDE_PATH
from bosch_analysis.stats import boot_weights, interval, ranking, weighted_recall
from bosch_analysis.train_checkpoints import RESULTS_DIR, SCORES_DIR, fold_rows
from bosch_retrain.common import PRIMARY_BUDGET, budget_size, top_k_mask

# Cost assumptions (D1). Unit: re-inspection of one part = 1.
REINSPECTION_COST = 1.0
# Amount saved by stopping one defect in line, whatever the point (1-10-100 rule scenarios).
SAVED_PER_DEFECT = (10, 100, 1000)
# Cost of one more station pass, in re-inspections: saved = this x stations left.
STATION_PASS_COST = (1, 10, 100)
PER_PARTS = 10_000
REFERENCE = "l3_entry"
FOLD_NAMES = ("fold1", "fold2")


def l3_path(visited, stations):
    """Main path, main path via S31 or S32, side path or other, from the visited L3 stations."""
    col = {s: i for i, s in enumerate(stations)}
    on_main = visited[:, [col[s] for s in MAIN_PATH if s in col]].any(axis=1)
    on_side = visited[:, [col[s] for s in SIDE_PATH if s in col]].any(axis=1)
    group = np.full(len(visited), "기타", dtype=object)
    group[on_main & ~on_side] = "주 경로"
    group[on_main & ~on_side & visited[:, col["L3_S31"]]] = "주 경로+S31"
    group[on_main & ~on_side & visited[:, col["L3_S32"]]] = "주 경로+S32"
    group[on_side & ~on_main] = "보조 경로"
    return group


def line_route(process, process_names):
    """Lines passed before L3, e.g. 'L0 → L3', from the L3 entry station counts."""
    visited = {line: np.zeros(len(process), dtype=bool) for line in ("L0", "L1", "L2")}
    for index, name in enumerate(process_names):
        if name.endswith("_count"):
            visited[name[:2]] |= process[:, index] > 0
    route = np.full(len(process), "", dtype=object)
    for line in ("L0", "L1", "L2"):
        route = np.where(visited[line], route + line + " → ", route)
    return route + "L3"


def load_context():
    with np.load("data/retrain/cache.npz") as cache:
        base = {key: cache[key] for key in ("ids", "labels", "start", "end")}
        process = cache["process"]
    names = json.loads((CP_DIR.parents[1] / "retrain" / "feature_names.json").read_text(encoding="utf-8"))
    routes = line_route(process, names["process"])
    del process
    with np.load(CP_DIR / "meta.npz") as meta:
        visited, stations = meta["visited"], [str(s) for s in meta["stations"]]
    remaining = {}
    for cp in BUILT:
        with np.load(CP_DIR / f"{cp['name']}.npz") as block:
            remaining[cp["name"]] = {key: block[key] for key in (
                "remaining_stations", "remaining_time", "remaining_time_last_record",
                "remaining_measurements", "reached")}
    return base, {"L3 경로": l3_path(visited, stations), "L0~L2 경로": routes}, remaining


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_models(base, folds, models):
    """Top 5% picks and paired bootstrap recall per model and fold."""
    per_fold = {name: {} for name in models}
    boots = {name: {} for name in models}
    for fold in FOLD_NAMES:
        evaluation = folds[fold][1]
        ids, labels = base["ids"][evaluation], base["labels"][evaluation].astype(np.int64)
        orders = {}
        for name in models:
            with np.load(SCORES_DIR / f"{name}_{fold}.npz") as saved:
                if not np.array_equal(saved["ids"], ids):
                    raise ValueError(f"{name} {fold}: score ids differ from the evaluation rows")
                scores = saved["scores"]
            k = budget_size(len(ids), PRIMARY_BUDGET)
            picks = top_k_mask(ids, scores, k)
            orders[name] = ranking(ids, scores)
            per_fold[name][fold] = {"picks": picks, "k": k, "caught": int(labels[picks].sum()),
                                    "defects": int(labels.sum()), "n": len(ids)}
            boots[name][fold] = []
        for weights in boot_weights(len(ids)):
            for name in models:
                boots[name][fold].append(weighted_recall(orders[name], labels, weights))
        print(f"{fold}: bootstrap done", flush=True)
    return per_fold, boots


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    base, groups, remaining = load_context()
    folds, _ = fold_rows(base["start"], base["end"])
    models = [cp["name"] for cp in BUILT if (SCORES_DIR / f"{cp['name']}_fold1.npz").is_file()]
    per_fold, boots = score_models(base, folds, models)
    figures = RESULTS_DIR / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rows_eval = np.concatenate([folds[f][1] for f in FOLD_NAMES])
    reference_boot = np.mean([boots[REFERENCE][f] for f in FOLD_NAMES], axis=0)
    reference_recall = np.mean([per_fold[REFERENCE][f]["caught"] / per_fold[REFERENCE][f]["defects"]
                                for f in FOLD_NAMES])

    # D3 table: recall per checkpoint, interval of the two-fold mean, paired difference vs L3 entry.
    table = []
    for cp in CHECKPOINTS:
        model = cp.get("same_as", cp["name"])
        if model not in models:
            continue
        runs = [per_fold[model][f] for f in FOLD_NAMES]
        recalls = [run["caught"] / run["defects"] for run in runs]
        mean_boot = np.mean([boots[model][f] for f in FOLD_NAMES], axis=0)
        rem = remaining[model]
        alert_time = rem["remaining_time_last_record" if cp["alert"] == "last_record" else "remaining_time"]
        caught_rows = np.concatenate([folds[f][1][per_fold[model][f]["picks"] & (base["labels"][folds[f][1]] == 1)]
                                      for f in FOLD_NAMES])
        inspected = sum(run["k"] for run in runs)
        caught = sum(run["caught"] for run in runs)
        table.append({
            "checkpoint": cp["name"], "label": cp["label"], "model": model,
            "main_path": cp["main_path"], "side_path": cp["side_path"],
            "recall_at_5_fold1": round(recalls[0], 4), "recall_at_5_fold2": round(recalls[1], 4),
            "recall_at_5_mean": round(float(np.mean(recalls)), 4),
            "ci95_low": round(interval(mean_boot)[0], 4), "ci95_high": round(interval(mean_boot)[1], 4),
            "diff_vs_l3_entry": round(float(np.mean(recalls) - reference_recall), 4),
            "diff_ci95_low": round(interval(mean_boot - reference_boot)[0], 4),
            "diff_ci95_high": round(interval(mean_boot - reference_boot)[1], 4),
            "caught": caught, "defects": sum(run["defects"] for run in runs), "inspected": inspected,
            "precision_at_5": round(caught / inspected, 5),
            "reached_share": round(float(rem["reached"][rows_eval].mean()), 4),
            "median_remaining_stations": float(np.median(rem["remaining_stations"][rows_eval])),
            "median_remaining_measurements": float(np.median(rem["remaining_measurements"][rows_eval])),
            "median_remaining_time": round(float(np.nanmedian(alert_time[rows_eval])), 3),
            "caught_mean_remaining_stations": round(float(np.mean(rem["remaining_stations"][caught_rows])), 3),
            "caught_median_remaining_time": round(float(np.nanmedian(alert_time[caught_rows])), 3),
        })
    write_csv(RESULTS_DIR / "d3_checkpoint_table.csv", table)

    # D3 cost table per 10,000 evaluated parts.
    n_total = sum(per_fold[REFERENCE][f]["n"] for f in FOLD_NAMES)
    cost_rows = []
    for row in table:
        inspected = row["inspected"] / n_total * PER_PARTS
        caught = row["caught"] / n_total * PER_PARTS
        stations = row["caught_mean_remaining_stations"]
        cost = {"checkpoint": row["checkpoint"], "label": row["label"],
                "inspected_per_10k": round(inspected, 1), "caught_per_10k": round(caught, 3),
                "random_caught_per_10k": round(row["defects"] / n_total * PER_PARTS * 0.05, 3),
                "break_even_saved_per_defect": round(inspected / caught, 1) if caught else None,
                "break_even_station_pass_cost": round(inspected / (caught * stations), 1)
                if caught and stations else None}
        for value in SAVED_PER_DEFECT:
            cost[f"net_if_saved_{value}x"] = round(caught * value - inspected * REINSPECTION_COST, 1)
        for value in STATION_PASS_COST:
            cost[f"net_if_station_pass_{value}x"] = round(caught * value * stations - inspected * REINSPECTION_COST, 1)
        cost_rows.append(cost)
    write_csv(RESULTS_DIR / "d3_cost_table.csv", cost_rows)

    # D5: per path, what each model flags, catches and misses (top 5% per fold).
    case_rows = []
    for kind, group_of in groups.items():
        for name in models:
            for group in sorted(set(group_of[rows_eval])):
                stats = {"parts": 0, "defects": 0, "flagged": 0, "caught": 0, "false_alarms": 0, "missed": 0}
                for fold in FOLD_NAMES:
                    evaluation = folds[fold][1]
                    in_group = group_of[evaluation] == group
                    y = base["labels"][evaluation][in_group] == 1
                    picks = per_fold[name][fold]["picks"][in_group]
                    stats["parts"] += int(in_group.sum())
                    stats["defects"] += int(y.sum())
                    stats["flagged"] += int(picks.sum())
                    stats["caught"] += int((picks & y).sum())
                    stats["false_alarms"] += int((picks & ~y).sum())
                    stats["missed"] += int((~picks & y).sum())
                case_rows.append({
                    "grouping": kind, "path": group, "checkpoint": name, **stats,
                    "defect_rate": round(stats["defects"] / stats["parts"], 5),
                    "flag_rate": round(stats["flagged"] / stats["parts"], 4),
                    "recall": round(stats["caught"] / stats["defects"], 4) if stats["defects"] else None,
                    "precision": round(stats["caught"] / stats["flagged"], 4) if stats["flagged"] else None,
                })
    write_csv(RESULTS_DIR / "d5_path_cases.csv", case_rows)

    summary = {
        "checkpoints": {row["checkpoint"]: row for row in table}, "cost": cost_rows, "path_cases": case_rows,
        "cost_assumptions": {
            "unit": "re-inspection of one part = 1", "saved_per_defect": SAVED_PER_DEFECT,
            "station_pass_cost": STATION_PASS_COST, "per_parts": PER_PARTS,
            "net_if_saved": "caught x saved per defect - inspected x 1",
            "net_if_station_pass": "caught x station pass cost x mean stations left for caught defects - inspected x 1",
        },
    }
    (RESULTS_DIR / "d3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    plot(table, figures)
    print(json.dumps(table, indent=1, ensure_ascii=False))


def plot(table, figures):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    labels = [row["label"].replace(" (참고 상한)", "\n(참고 상한)") for row in table]
    x = np.arange(len(table))
    mean = np.array([row["recall_at_5_mean"] for row in table])
    low = np.array([row["ci95_low"] for row in table])
    high = np.array([row["ci95_high"] for row in table])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True, height_ratios=(3, 2))
    ax1.errorbar(x, mean, yerr=[mean - low, high - mean], fmt="o-", color="#2f6db5", capsize=5,
                 label="재검사 5%로 잡은 불량 비율 (검증 1·2회차 평균, 95% 구간)")
    ax1.axhline(0.05, color="#999999", linestyle="--", label="무작위로 고를 때 (5%)")
    for xi, m in zip(x, mean):
        ax1.annotate(f"{m:.1%}", (xi, m), textcoords="offset points", xytext=(8, 6), fontsize=9)
    ax1.set_ylabel("잡은 불량 비율")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_title("예측 지점별로 잡는 불량과 남은 시간 (같은 모델)")
    times = [row["median_remaining_time"] for row in table]
    ax2.bar(x, times, color="#c9d8ee")
    for xi, t, s in zip(x, times, [row["median_remaining_stations"] for row in table]):
        ax2.annotate(f"{t:g} · 스테이션 {s:g}곳", (xi, t), textcoords="offset points", xytext=(0, 3),
                     ha="center", fontsize=9)
    ax2.set_ylim(0, max(times) * 1.25 if max(times) else 1)
    ax2.set_ylabel("공정 끝까지 남은 시간\n(경보 시각부터, 중앙값)", fontsize=9)
    ax2.set_xticks(x, labels)
    ax2.set_xlabel("예측 지점 (시간은 Bosch 시간 단위, 0.01 간격 기록)")
    fig.tight_layout()
    fig.savefig(figures / "d3_checkpoint_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
