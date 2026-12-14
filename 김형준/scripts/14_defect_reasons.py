# ==============================================================================
#  불량 부품은 무엇이 다른가 — "왜 불량일까"의 단서 찾기
#  scripts/14_defect_reasons.py      .venv/bin/python scripts/14_defect_reasons.py   (약 1분, 메모리 적게 씀)
#
#  주의: 데이터에는 불량 "원인"이 적혀 있지 않습니다 (측정값 이름·의미 비공개, 불량 사유 칸 없음).
#        여기서 찾는 것은 "불량과 함께 자주 나타나는 특징"이고, 원인이라고 단정할 수는 없습니다.
#  기준: train 1,183,747개 전체, 불량률 0.581%
# ==============================================================================
import os, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT)
import numpy as np, polars as pl

st = pl.read_parquet("data/interim/station_time.parquet")          # Id, S0~S51(스테이션별 시각), Response
S = [f"S{i}" for i in range(52)]
LINE = {**{f"S{i}": 0 for i in range(0, 24)}, "S24": 1, "S25": 1, **{f"S{i}": 2 for i in range(26, 29)},
        **{f"S{i}": 3 for i in range(29, 52)}}
st = st.with_columns(pl.min_horizontal(S).alias("t0"), pl.max_horizontal(S).alias("t1"))
y = st["Response"].to_numpy(); P0 = y.mean(); ND = int(y.sum())
print(f"부품 {len(y):,}개 · 불량 {ND:,}개 · 불량률 {P0:.3%}")

def report(name, mask):
    m = np.asarray(mask, bool); n = int(m.sum()); d = int(y[m].sum())
    return {"특징": name, "해당 부품": n, "그중 불량": d, "불량률%": round(100 * d / max(n, 1), 2),
            "평균 대비 배": round(d / max(n, 1) / P0, 1), "전체 불량 중 비율%": round(100 * d / ND, 1)}
rows = []

# 1) 지나간 스테이션
print("\n[1] 스테이션별 (지나간 부품의 불량률)")
srows = [report(f"{s} 통과 (L{LINE[s]})", st[s].is_not_null().to_numpy()) for s in S]
srows = [r for r in srows if r["해당 부품"] >= 1000]
srows.sort(key=lambda r: -r["불량률%"])
for r in srows[:6] + srows[-3:]:
    print("  ", r)
rows += srows[:5]

# 2) 라인 경로
print("\n[2] 라인 경로")
lines = st.select([pl.any_horizontal([pl.col(s).is_not_null() for s in S if LINE[s] == L]).alias(f"L{L}") for L in range(4)])
lab = np.array(["→".join(f"L{L}" for L in range(4) if r[L]) for r in lines.iter_rows()])
for p in sorted(set(lab), key=lambda p: -(lab == p).sum())[:6]:
    r = report(f"경로 {p}", lab == p); print("  ", r)
    if r["해당 부품"] > 2000: rows.append(r)

# 3) 공정에 걸린 시간
print("\n[3] 공정 소요 시간 (시작~끝)")
dur = (st["t1"] - st["t0"]).to_numpy()
qs = np.nanquantile(dur, [0.2, 0.4, 0.6, 0.8, 0.9])
for lo, hi, nm in [(-1, qs[0], "하위 20% (빠름)"), (qs[1], qs[2], "중간 20%"), (qs[3], np.inf, "상위 20% (오래 걸림)"),
                   (qs[4], np.inf, "상위 10%")]:
    r = report(f"소요 시간 {nm}", (dur > lo) & (dur <= hi)); print("  ", r)
rows.append(report("소요 시간 상위 10% (오래 걸림)", dur > qs[4]))

# 4) 투입 순서 · 같은 묶음
print("\n[4] 투입 순서와 같은 묶음")
pat = re.compile(r"L\d+_S\d+_D\d+")
def times(split):
    f = f"data/parquet/{split}_date.parquet"
    cs = [c for c in pl.scan_parquet(f).collect_schema().names() if pat.fullmatch(c)]
    return pl.scan_parquet(f).select("Id", pl.min_horizontal(cs).alias("ts")).collect(engine="streaming")
allp = pl.concat([times("train"), times("test")]).filter(pl.col("ts").is_not_null()).sort(["ts", "Id"])
allp = allp.with_columns((pl.col("Id") - pl.col("Id").shift(1)).alias("gap"))
g = st.select("Id").join(allp, on="Id", how="left")["gap"].to_numpy()
rows.append(report("번호가 바로 앞 부품과 이어짐 (투입 순서)", g == 1)); print("  ", rows[-1])
grp = st.select("Id", "t0", "Response").with_columns(
    (pl.col("Response").sum().over("t0") - pl.col("Response")).alias("sib_d"), pl.len().over("t0").alias("grp_n"))
sib = grp["sib_d"].to_numpy(); gn = grp["grp_n"].to_numpy()
rows.append(report("같은 시각에 투입된 다른 부품 중 불량 있음", sib > 0)); print("  ", rows[-1])
print("  ", report("같은 시각 묶음 크기 50 이상", gn >= 50))

# 5) 측정값 (모델이 중요하게 쓴 칸)
print("\n[5] 측정값 (값이 있을 때 / 극단값일 때)")
COLS = ["L3_S32_F3850", "L1_S24_F1632", "L3_S33_F3865", "L3_S34_F3882", "L3_S38_F3960"]
num = pl.read_parquet("data/parquet/train_numeric.parquet", columns=["Id"] + COLS)
num = st.select("Id").join(num, on="Id", how="left")
for c in COLS:
    v = num[c].to_numpy().astype(float); has = ~np.isnan(v)
    r = report(f"{c} 값 있음", has); print("  ", r, f"| 빈칸일 때 불량률 {100 * y[~has].mean():.2f}%")
    if has.sum() > 0:
        hi_q, lo_q = np.nanquantile(v, 0.95), np.nanquantile(v, 0.05)
        print("     값 상위 5%:", report(f"{c} 상위 5%", has & (v >= hi_q))["불량률%"], "%  · 하위 5%:",
              report(f"{c} 하위 5%", has & (v <= lo_q))["불량률%"], "%")
rows.append(report("L3_S32_F3850 측정값 있음", ~np.isnan(num["L3_S32_F3850"].to_numpy().astype(float))))

# 6) 불량 부품 중 몇 %가 위 신호 중 하나라도 가졌나
print("\n[6] 신호 겹침")
s32 = st["S32"].is_not_null().to_numpy()
flags = {"S32 통과": s32, "번호 이어짐": g == 1, "같은 시각 묶음에 다른 불량": sib > 0, "소요 시간 상위 10%": dur > qs[4]}
anyf = np.any(np.vstack(list(flags.values())), axis=0)
print(f"  불량 {ND:,}개 중 신호가 하나라도 있는 부품: {y[anyf].sum():,}개 ({y[anyf].mean() * 0 + y[anyf].sum() / ND:.1%})")
print(f"  정상 부품 중 신호가 하나라도 있는 비율: {anyf[y == 0].mean():.1%}")
cnt = np.vstack(list(flags.values())).sum(0)
for k in range(5):
    m = cnt == k
    print(f"  신호 {k}개: 부품 {m.sum():>9,} · 불량률 {100 * y[m].mean():.2f}%")

# 7) 불량 부품 예시 5개
print("\n[7] 불량 부품 예시")
ids = st["Id"].to_numpy(); idx = np.flatnonzero(y == 1)[[0, 500, 1500, 3000, 5000]]
for i in idx:
    fl = [k for k, v in flags.items() if v[i]]
    print(f"  Id {ids[i]}: 경로 {lab[i]} · 소요 {dur[i]:.2f} · 신호 {fl if fl else '없음'}")

import pandas as pd
pd.DataFrame(rows).to_csv("logs/14_defect_reasons.csv", index=False, encoding="utf-8-sig")
print("\n끝")
