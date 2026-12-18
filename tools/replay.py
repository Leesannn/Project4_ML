"""리플레이(S5): 지난 부품을 시간 순서대로 /predict 에 보내고, 부품마다 경보 지점과 최종 검사까지 남은 시간을 기록한다.
담당: 박은서. 지점 계산은 설호현 님 bosch_analysis(checkpoints·sample_requests)를 그대로 쓴다.

두 가지 방법
    # 1) 설호현 님 시험 부품 27개 (+ 거절돼야 하는 요청 1개)
    python -m bosch_analysis.sample_requests --data-dir <원본 CSV 폴더>
    python -m tools.replay --requests-dir data/analysis/sample_requests

    # 2) 원본 train CSV에서 구간을 골라 부품 여러 개 (기본: 최종 평가 구간 시작 1356.08부터 200개)
    python -m tools.replay --data-dir <원본 CSV 폴더> --start 1356.08 --parts 200

    # 3) 마지막 확인용: Kaggle test 파일(정답 없음)을 서비스에 흘려 보기
    python -m tools.replay --data-dir <원본 CSV 폴더> --split test --start 0 --parts 1000
       test 는 정답(Response)이 없어서 요약에는 판정 개수(RECHECK/PASS/HOLD)와 남은 시간만 나온다.

    공통 옵션: --api http://127.0.0.1:8000  --pause 0.2 (요청 사이 쉬는 초, 시연용)

결과: evidence/replay/<시각>/
    replay.jsonl   요청 한 건마다 한 줄 (d1_handoff 3절의 8개 필드 + 판정·점수·모델 버전·정답)
    summary.json   지점별 경보 수, HOLD 수, 잡은 불량, 경보 뒤 남은 시간 중앙값

주의: 2)에서 최종 평가 구간 부품을 채점한 숫자는 시연용이다. 모델 비교·선택 근거로 쓰지 않는다(d1_handoff).
원본 데이터와 요청 파일은 git에 올리지 않는다(data/, evidence/ 는 제외돼 있음).
"""
import argparse
import json
import statistics
import time
from datetime import datetime
from itertools import zip_longest
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

SERVED = ("prior_line_end", "l3_entry", "l3_mid")
ORDER = {name: i for i, name in enumerate(SERVED)}
TICK = 0.01
FIELDS = ("part_id", "checkpoint", "cutoff", "alert_time", "remaining_time", "remaining_stations", "reached", "alert")


# ---------------------------------------------------------------------------
# 요청 만들기
# ---------------------------------------------------------------------------


def events_from_requests_dir(folder: Path) -> list[dict]:
    """sample_requests 결과 폴더: expected.json 의 기대값 + <case>__<checkpoint>.json 요청."""
    expected = json.loads((folder / "expected.json").read_text(encoding="utf-8"))
    events = []
    for row in expected:
        body = json.loads((folder / f"{row['case']}__{row['checkpoint']}.json").read_text(encoding="utf-8"))
        events.append({"request": body, "expect": "reject" if str(row.get("expect", "")).startswith("reject")
                       else "accept", "label": row.get("label"), "case": row["case"],
                       **{k: row.get(k) for k in ("alert_time", "remaining_time", "remaining_stations", "reached")}})
    # 거절 시험 요청은 alert_time 이 없으므로 같은 부품·지점의 정상 요청 바로 뒤에 둔다
    known = {(e["request"]["part_id"], e["request"]["checkpoint"]): e["alert_time"] for e in events
             if e["alert_time"] is not None}
    for e in events:
        if e["alert_time"] is None:
            e["alert_time"] = known.get((e["request"]["part_id"], e["request"]["checkpoint"]), e["request"]["cutoff"])
    return events


def part_events(part_id, dates, values, date_groups, numeric_groups, label=None) -> list[dict]:
    """부품 하나의 지점별 요청. bosch_analysis/sample_requests.py main() 과 같은 계산."""
    from bosch_analysis.checkpoints import BUILT, cutoffs, station_times
    from bosch_analysis.sample_requests import known_records

    stations = list(date_groups)
    first = station_times(pd.DataFrame([dates.to_numpy(dtype=float)], columns=dates.index), date_groups)
    end = np.array([float(np.nanmax(dates.to_numpy()))])
    cuts = cutoffs(first, stations, end, tuple(cp for cp in BUILT if cp["name"] in ("l3_entry", "l3_mid")))
    l3_cut = float(cuts["l3_entry"][0][0])
    events = []
    for name in SERVED:
        if name == "prior_line_end":
            upstream = [dates[c] for s, cols in date_groups.items() if not s.startswith("L3_")
                        for c in cols if dates[c] < l3_cut]
            alert = round(max(upstream), 2) if upstream else None
            cut = round(alert + TICK, 2) if alert is not None else l3_cut
            reached = alert is not None
        else:
            cut_array, reached_array = cuts[name]
            cut, reached = round(float(cut_array[0]), 2), bool(reached_array[0])
            alert = cut
        alert_time = alert if alert is not None else cut
        records = known_records(dates, values, date_groups, numeric_groups, cut)
        remaining = sum(bool((dates[cols] >= cut).any()) for cols in date_groups.values())
        events.append({"request": {"part_id": int(part_id), "checkpoint": name, "cutoff": cut, "records": records},
                       "expect": "accept", "label": label, "case": None, "alert_time": alert_time,
                       "remaining_time": round(float(end[0]) - alert_time, 2), "remaining_stations": int(remaining),
                       "reached": reached})
    return events


def pick_parts(root: Path, start: float, end: float | None, n_parts: int, split: str = "train") -> dict[int, int | None]:
    """L3에 들어간 부품 중 첫 기록 시각이 [start, end) 인 것을 시간 순으로 n_parts 개. {Id: 정답(test면 None)}."""
    from bosch_analysis.checkpoints import schema
    from bosch_l3_baseline.train import original_csv, read_chunks

    date_groups, _ = schema(root)  # 열 구성은 train 과 test 가 같다
    date_columns = [c for cols in date_groups.values() for c in cols]
    l3_columns = [c for s, cols in date_groups.items() if s.startswith("L3_") for c in cols]
    found = []
    dreader = read_chunks(original_csv(root, f"{split}_date.csv"), ["Id", *date_columns], "float32")
    lreader = (read_chunks(original_csv(root, "train_numeric.csv"), ["Id", "Response"], "float32")
               if split == "train" else None)
    with dreader:
        for dates, labels in zip_longest(dreader, lreader or []):
            first = dates[date_columns].min(axis=1).to_numpy()
            in_l3 = dates[l3_columns].notna().any(axis=1).to_numpy()
            keep = in_l3 & (first >= start) & ((first < end) if end is not None else True)
            ys = labels["Response"].to_numpy()[keep] if labels is not None else [None] * int(keep.sum())
            for pid, t, y in zip(dates["Id"].to_numpy()[keep], first[keep], ys):
                found.append((float(t), int(pid), None if y is None else int(y)))
            print(f"부품 고르는 중: {len(found):,}개 후보", end="\r", flush=True)
    if lreader is not None:
        lreader.close()
    found.sort(key=lambda x: (x[0], x[1]))
    print()
    return {pid: y for _, pid, y in found[:n_parts]}


def read_parts(root: Path, wanted: set, split: str = "train"):
    """원하는 Id 의 원본 날짜·측정값 (sample_requests.read_parts 와 같고, test 파일도 읽는다)."""
    from bosch_analysis.checkpoints import schema
    from bosch_l3_baseline.train import original_csv, read_chunks

    date_groups, numeric_groups = schema(root)
    date_columns = [c for cols in date_groups.values() for c in cols]
    numeric_columns = [c for cols in numeric_groups.values() for c in cols]
    found = {}
    with (read_chunks(original_csv(root, f"{split}_date.csv"), ["Id", *date_columns], "float64") as dreader,
          read_chunks(original_csv(root, f"{split}_numeric.csv"), ["Id", *numeric_columns], "float64") as nreader):
        for dates, values in zip_longest(dreader, nreader):
            if dates is None or values is None or not np.array_equal(dates["Id"].to_numpy(), values["Id"].to_numpy()):
                raise ValueError("날짜 CSV와 측정값 CSV의 행이 맞지 않습니다")
            hit = dates["Id"].isin(wanted).to_numpy()
            if hit.any():
                for (_, d), (_, v) in zip(dates[hit].iterrows(), values[hit].iterrows()):
                    found[int(d["Id"])] = (d.drop("Id"), v.drop("Id"))
            if len(found) == len(wanted):
                break
    return found, date_groups, numeric_groups


def events_from_data(root: Path, start: float, end: float | None, n_parts: int, split: str = "train") -> list[dict]:
    labels = pick_parts(root, start, end, n_parts, split)
    found, date_groups, numeric_groups = read_parts(root, set(labels), split)
    events = []
    for pid, y in labels.items():
        dates, values = found[pid]
        events += part_events(pid, dates, values, date_groups, numeric_groups, label=y)
    return events


# ---------------------------------------------------------------------------
# 보내고 기록하기
# ---------------------------------------------------------------------------


def replay(events: list[dict], post, pause: float = 0.0) -> list[dict]:
    """경보를 낼 수 있는 시각 순서대로 보낸다. 같은 시각이면 앞 지점부터."""
    rows = []
    events = sorted(events, key=lambda e: (e["alert_time"], ORDER[e["request"]["checkpoint"]],
                                           e["expect"] == "reject"))
    for i, e in enumerate(events, 1):
        req = e["request"]
        r = post(req)
        body = r.json()
        decision = body.get("decision")
        row = {"part_id": req["part_id"], "checkpoint": req["checkpoint"], "cutoff": req["cutoff"],
               "alert_time": e["alert_time"], "remaining_time": e["remaining_time"],
               "remaining_stations": e["remaining_stations"], "reached": e["reached"],
               "alert": decision == "RECHECK",
               "decision": decision, "score": body.get("score"), "threshold": body.get("threshold"),
               "model_version": body.get("model_version"), "reason": body.get("reason"),
               "label": e["label"], "case": e["case"], "n_records": len(req["records"]),
               "status": r.status_code, "expect": e["expect"],
               "ok": (r.status_code == 422) if e["expect"] == "reject" else (r.status_code == 200),
               "sent_at": datetime.now().isoformat(timespec="seconds")}
        if r.status_code == 422:
            row["problems"] = body.get("problems")
        row["records"] = req["records"]
        rows.append(row)
        print(f"[{i}/{len(events)}] t={e['alert_time']} 부품 {req['part_id']} {req['checkpoint']}: "
              f"{decision or r.status_code} {row['score'] if row['score'] is not None else ''}", flush=True)
        if pause:
            time.sleep(pause)
    return rows


def summarize(rows: list[dict]) -> dict:
    """지점별 판정 개수와 경보 뒤 남은 시간. 정답이 있으면(train) 잡은 불량·잘못된 경보도 센다."""
    has_label = any(r["label"] is not None for r in rows)
    out = {"requests": len(rows), "unexpected": sum(not r["ok"] for r in rows), "has_label": has_label,
           "by_checkpoint": {}}
    for name in SERVED:
        sub = [r for r in rows if r["checkpoint"] == name and r["status"] == 200]
        alerts = [r for r in sub if r["alert"]]
        item = {
            "parts": len(sub),
            "decisions": {d: sum(r["decision"] == d for r in sub) for d in ("RECHECK", "PASS", "HOLD")},
            "alerts": len(alerts),
            "hold": sum(r["decision"] == "HOLD" for r in sub),
            "median_remaining_time_at_alert": statistics.median([r["remaining_time"] for r in alerts])
            if alerts else None,
        }
        if has_label:
            defects = [r for r in sub if r["label"] == 1]
            item.update(defects=len(defects), caught_defects=sum(r["alert"] for r in defects),
                        false_alarms=sum(r["alert"] and r["label"] == 0 for r in sub))
        out["by_checkpoint"][name] = item
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--requests-dir", type=Path, help="sample_requests 결과 폴더")
    src.add_argument("--data-dir", type=Path, help="원본 train_date.csv·train_numeric.csv 폴더")
    parser.add_argument("--split", choices=("train", "test"), default="train",
                        help="train: 정답 있음(구간 골라 시연) / test: Kaggle test 파일, 정답 없음(마지막 확인용)")
    parser.add_argument("--start", type=float, default=1356.08, help="부품 첫 기록 시각 하한 (--data-dir)")
    parser.add_argument("--end", type=float, default=None, help="부품 첫 기록 시각 상한 (--data-dir)")
    parser.add_argument("--parts", type=int, default=200, help="부품 개수 (--data-dir)")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--pause", type=float, default=0.0)
    parser.add_argument("--out", type=Path, default=Path("evidence/replay"))
    args = parser.parse_args()

    events = (events_from_requests_dir(args.requests_dir) if args.requests_dir
              else events_from_data(args.data_dir, args.start, args.end, args.parts, args.split))
    model = httpx.get(f"{args.api}/model", timeout=10).json()
    with httpx.Client(timeout=30) as client:
        rows = replay(events, lambda body: client.post(f"{args.api}/predict", json=body), args.pause)

    out = args.out / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "replay.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"api": args.api, "model": model,
               "source": str(args.requests_dir or args.data_dir),
               "window": None if args.requests_dir else {"split": args.split, "start": args.start, "end": args.end,
                                                      "parts": args.parts},
               **summarize(rows)}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["by_checkpoint"], ensure_ascii=False, indent=1))
    print(f"요청 {summary['requests']}건, 기대와 다른 응답 {summary['unexpected']}건 -> {out}")


if __name__ == "__main__":
    main()
