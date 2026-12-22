"""Kaggle test 전체를 운영 champion 모델로 일괄 채점 (API 요청 대신 표 단위로 같은 규칙 적용). 담당: 황유민.

실행: deploy/k8s/bosch-test-batch-score.yaml (쿠버 Job, 예측 API 이미지 사용)

지점 규칙은 tools/replay.py part_events + bosch_analysis.sample_requests.known_records 와 같다.
  - prior_line_end: L3 진입 전 마지막 L0~L2 기록 + 0.01
  - l3_entry: L3 첫 도착 시각 (L3에 안 가면 마지막 기록)
  - 측정값은 그 스테이션 날짜가 모두(빈칸 없이) 지점 시각보다 앞설 때만 넣는다.
비교는 리플레이와 같이 float32 로 한다.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

from bosch_analysis.checkpoints import BUILT, cutoffs, schema, station_times
from bosch_analysis.sample_requests import known_records
from bosch_l3_baseline.train import original_csv
from serving import model_store
from serving.contract import decide
from serving.predict import feature_spec
from tools.replay import part_events

DATA = Path(os.environ.get("DATA_DIR", "/data"))
OUT = Path(os.environ.get("OUT_DIR", "/out"))
CHUNK = int(os.environ.get("CHUNK", "50000"))
API = os.environ.get("API", "http://bosch-serving.serving.svc.cluster.local:8000")
N_CHECK = int(os.environ.get("N_CHECK", "200"))
MAX_CHUNKS = int(os.environ.get("MAX_CHUNKS", "0"))
TICK = np.float32(0.01)
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)


model_store.load(model_store.MODEL_NAME)
m = model_store.bundle()
spec = feature_spec(m.model)
assert spec is not None and spec["kind"] == "numeric", spec
numeric_names = spec["numeric_names"]
log(f"model {model_store.MODEL_NAME} v{m.version} threshold {m.threshold} inputs {len(numeric_names)}")

date_groups, numeric_groups = schema(DATA)
stations = list(date_groups)
date_cols = [c for cols in date_groups.values() for c in cols]
num_station = np.array(["_".join(c.split("_")[:2]) for c in numeric_names])
st_index = {s: i for i, s in enumerate(stations)}
num_station_idx = np.array([st_index[s] for s in num_station])
l3_mask = np.array([s.startswith("L3_") for s in stations])
date_station_idx = np.concatenate([[i] * len(cols) for i, cols in enumerate(date_groups.values())])
upstream_date = ~l3_mask[date_station_idx]
cps = tuple(cp for cp in BUILT if cp["name"] == "l3_entry")

dreader = pd.read_csv(original_csv(DATA, "test_date.csv"), usecols=["Id", *date_cols], dtype=dict.fromkeys(date_cols, "float32") | {"Id": "int64"}, chunksize=CHUNK)
nreader = pd.read_csv(original_csv(DATA, "test_numeric.csv"), usecols=["Id", *numeric_names], dtype=dict.fromkeys(numeric_names, "float32") | {"Id": "int64"}, chunksize=CHUNK)
creader = pd.read_csv(original_csv(DATA, "test_categorical.csv"), usecols=["Id"], dtype={"Id": "int64"}, chunksize=CHUNK)

parts, check, rule_mismatch = [], [], []
rng = np.random.default_rng(20261222)
for k, (dch, nch, cch) in enumerate(zip(dreader, nreader, creader)):
    ids = dch["Id"].to_numpy()
    assert (ids == nch["Id"].to_numpy()).all() and (ids == cch["Id"].to_numpy()).all(), "Id order differs"
    D = dch[date_cols].to_numpy(dtype=np.float32)
    X = nch[numeric_names].to_numpy(dtype=np.float32)
    first = station_times(dch[date_cols].astype(float), date_groups)
    end = np.nanmax(np.where(np.isnan(D), -np.inf, D), axis=1).astype(np.float64)
    has_any = np.isfinite(end)
    end = np.where(has_any, end, np.nan)
    l3_cut64, l3_reached = cutoffs(first, stations, np.nan_to_num(end, nan=np.inf), cps)["l3_entry"]
    l3_cut = np.round(l3_cut64, 2).astype(np.float32)          # round(float(cut), 2), 비교는 float32
    up = np.where(upstream_date[None, :] & (D < l3_cut[:, None]), D, -np.inf).max(axis=1)
    has_up = np.isfinite(up)
    alert_p = np.where(has_up, np.round(up, 2), np.nan).astype(np.float32)
    cut_p = np.where(has_up, np.round(alert_p + TICK, 2), l3_cut).astype(np.float32)
    rows = {"Id": ids, "visited_l3": l3_reached, "end": end}
    for name, cut, alert in (("prior_line_end", cut_p, np.where(has_up, alert_p, cut_p)), ("l3_entry", l3_cut, l3_cut)):
        before = D < cut[:, None]
        # 스테이션 날짜가 모두 cut 앞(빈칸이면 False) -> 그 스테이션 측정값 사용
        idx_start = np.cumsum([0] + [len(c) for c in date_groups.values()])
        all_before = np.column_stack([before[:, idx_start[i]:idx_start[i + 1]].all(axis=1) for i in range(len(stations))])
        Xc = np.where(all_before[:, num_station_idx], X, np.nan).astype(np.float32)
        score = np.round(m.model.predict_proba(Xc)[:, 1], 6)
        remaining_st = np.column_stack([(D[:, idx_start[i]:idx_start[i + 1]] >= cut[:, None]).any(axis=1) for i in range(len(stations))]).sum(axis=1)
        rows[f"{name}_cut"] = cut
        rows[f"{name}_alert_time"] = alert
        rows[f"{name}_score"] = score
        rows[f"{name}_remaining_time"] = np.round(end - alert.astype(np.float64), 2)
        rows[f"{name}_remaining_stations"] = remaining_st
        rows[f"{name}_n_inputs"] = (~np.isnan(Xc)).sum(axis=1)
    df = pd.DataFrame(rows)
    parts.append(df)
    if k == 0 and N_CHECK:
        pick = rng.choice(np.flatnonzero(l3_reached), size=min(N_CHECK, int(l3_reached.sum())), replace=False)
        dcols = dch[date_cols]
        for j in pick:
            dates = dcols.iloc[j]
            values = nch.iloc[j][numeric_names]
            all_num = [c for cols in numeric_groups.values() for c in cols]
            ref = {e["request"]["checkpoint"]: e for e in part_events(ids[j], dates, values.reindex(all_num), date_groups, numeric_groups)}
            for name in ("prior_line_end", "l3_entry"):
                cut = df.at[j, f"{name}_cut"]
                r_ev = ref[name]
                if (round(float(cut), 2) != round(float(r_ev["request"]["cutoff"]), 2)
                        or abs(float(df.at[j, f"{name}_remaining_time"]) - r_ev["remaining_time"]) > 0.011
                        or int(df.at[j, f"{name}_remaining_stations"]) != r_ev["remaining_stations"]):
                    rule_mismatch.append({"part_id": int(ids[j]), "checkpoint": name, "batch_cut": float(cut),
                                          "replay_cut": r_ev["request"]["cutoff"]})
                rec = known_records(dates, values, date_groups, {s: [c for c in numeric_groups.get(s, []) if c in set(numeric_names)] for s in date_groups}, cut)
                check.append({"part_id": int(ids[j]), "checkpoint": name, "cutoff": round(float(cut), 2), "records": rec,
                              "batch_score": float(df.at[j, f"{name}_score"])})
    log(f"chunk {k}: {len(ids)} parts, total {sum(len(p) for p in parts)}")
    if MAX_CHUNKS and k + 1 >= MAX_CHUNKS:
        break

res = pd.concat(parts, ignore_index=True)
res.to_csv(OUT / "test_scores.csv.gz", index=False, compression="gzip")
log(f"scored {len(res)} parts")

# 운영 API와 점수 일치 확인 (같은 규칙으로 만든 요청을 실제 /predict 에 보냄)
mismatch, api_rows = [], []
if check:
    import httpx
    with httpx.Client(base_url=API, timeout=30) as client:
        for c in check:
            body = {k: c[k] for k in ("part_id", "checkpoint", "cutoff", "records")}
            r = client.post("/predict", json=body).json()
            api_rows.append({"part_id": c["part_id"], "checkpoint": c["checkpoint"], "batch": c["batch_score"],
                             "api": r.get("score"), "decision": r.get("decision")})
            if r.get("score") is None or abs(r["score"] - c["batch_score"]) > 1e-6:
                mismatch.append(api_rows[-1])
    log(f"api check {len(check)} requests, mismatch {len(mismatch)}")

thr = m.threshold
summary = {"model": model_store.MODEL_NAME, "version": m.version, "threshold": thr, "n_inputs": len(numeric_names),
           "parts_total": int(len(res)), "parts_visited_l3": int(res["visited_l3"].sum()),
           "api_check": {"requests": len(check), "mismatch": len(mismatch), "examples": mismatch[:5]},
           "replay_rule_check": {"requests": len(check), "mismatch": len(rule_mismatch), "examples": rule_mismatch[:5]},
           "elapsed_sec": round(time.time() - t0, 1), "checkpoints": {}}
l3 = res[res["visited_l3"]]
for name in ("prior_line_end", "l3_entry"):
    for scope, d in (("all", res), ("visited_l3", l3)):
        rc = d[f"{name}_score"] >= thr
        summary["checkpoints"].setdefault(name, {})[scope] = {
            "parts": int(len(d)), "recheck": int(rc.sum()), "recheck_rate": round(float(rc.mean()), 5),
            "median_remaining_time": float(d.loc[rc, f"{name}_remaining_time"].median()) if rc.any() else None,
            "median_remaining_stations": float(d.loc[rc, f"{name}_remaining_stations"].median()) if rc.any() else None,
            "score_quantiles": {q: round(float(d[f"{name}_score"].quantile(q)), 6) for q in (0.5, 0.9, 0.95, 0.99)},
            "no_inputs": int((d[f"{name}_n_inputs"] == 0).sum())}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
pd.DataFrame(api_rows).to_csv(OUT / "api_check.csv", index=False)
print(json.dumps(summary, indent=1, ensure_ascii=False))
