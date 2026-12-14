# ==============================================================================
#  공통 레시피 — Bosch 불량 예측 (5팀 복식부기)
#  scripts/recipe.py
#
#  강사님 파트 1 STEP 09 의 run(params) · 파트 2 STEP 04 의 run_mlflow(params) 와 같은 모양입니다.
#  5팀 모두 이 파일을 고치지 않고 그대로 씁니다. 바꾸는 것은 params 뿐입니다.
#
#  params 의 다섯 축 (팀마다 하나씩 책임, 기록에는 늘 다섯 개가 다 남음 = 복식부기)
#    ① checkpoint : "upstream"(L0~L2 만, L3 들어가기 전) | "final"(L0~L3 전부)
#    ② cost_ratio : r = 불량 하나 놓친 비용 ÷ 재검사 한 번 비용. 기준선 = 1/r
#    ③ drop_rule  : "none" | "null99"(학습 구간에서 99% 이상 빈 칸 버림) | "neg10"(정상 부품 10%만 학습)
#    ④ path_feats : True | False  (스테이션 통과 여부 · 지나간 스테이션 수 · 소요시간 · 경로 빈도)
#    ⑤ period     : "valid"(시간 순 앞 80% 학습 / 뒤 20% 평가) | "a-b"(t < a 로 학습, a <= t < b 평가)
#
#  비용 계산 (재검사 한 번 = 1 로 놓은 단위)
#    경보 1건 = 재검사 1, 놓친 불량 1건 = r
#    모델 없음(경보 0) 의 비용 = 평가 구간 불량 수 × r
#    saving = 모델 없음 비용 − 모델 비용   (0 보다 커야 모델을 쓸 가치가 있음)
# ==============================================================================
import os
import re
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]          # 프로젝트 폴더 (어느 PC 든 상대 위치)
PQ = ROOT / "data" / "parquet"
SEED = 42                                           # 수업과 같은 고정값
EXPERIMENT = "bosch-defect"                         # 장부 이름 (5팀 공용)

DEFAULTS = {"checkpoint": "upstream", "cost_ratio": 10, "drop_rule": "null99",
            "path_feats": True, "period": "valid"}
CHOICES = {"checkpoint": ["upstream", "final"], "drop_rule": ["none", "null99", "neg10"],
           "path_feats": [True, False]}
LINES = {"upstream": {0, 1, 2}, "final": {0, 1, 2, 3}}
LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, verbose=-1,
                  seed=SEED, deterministic=True, force_row_wise=True, num_threads=os.cpu_count())
N_ROUNDS = 300
_pat = re.compile(r"L(\d+)_S(\d+)_[FD]\d+")
_cache = {}


# ── 1. 데이터 (한 번 읽어 메모리에 둠) ──────────────────────────────────────────
def load():
    """train 부품 전체: Id · Response · t_start · 측정값 968칸 · 스테이션 시각 52칸."""
    if "base" in _cache:
        return _cache["base"]
    by_st = {}
    for c in pl.scan_parquet(PQ / "train_date.parquet").collect_schema().names():
        if (m := _pat.fullmatch(c)):
            by_st.setdefault(int(m[2]), []).append(c)
    st = (pl.scan_parquet(PQ / "train_date.parquet")
          .select("Id", *[pl.min_horizontal(cs).alias(f"t_S{s}") for s, cs in sorted(by_st.items())])
          .collect(engine="streaming"))
    tcols = [c for c in st.columns if c.startswith("t_S")]
    st = st.with_columns(pl.min_horizontal(tcols).alias("t_start"))
    num = pl.read_parquet(PQ / "train_numeric.parquet")
    base = num.join(st, on="Id").filter(pl.col("t_start").is_not_null())   # 시각 없는 582개 제외
    line_of = {}
    for c in base.columns:
        if (m := _pat.fullmatch(c)):
            line_of[c] = int(m[1])
            line_of[f"t_S{m[2]}"] = int(m[1])
    _cache.update(base=base, line_of=line_of,
                  fingerprint=f"{num.height}_{int(num['Response'].sum())}_{num.width}")
    return base


def data_fingerprint():
    """같은 데이터로 했는지 확인하는 지문 (행 수 _ 불량 수 _ 칸 수). 모든 팀원이 같아야 함."""
    load()
    return _cache["fingerprint"]


# ── 2. 나누기 (⑤ period) ─────────────────────────────────────────────────────
def split_mask(base, period):
    t = base["t_start"]
    if period == "valid":
        cut = t.quantile(0.8)
        return (t <= cut).to_numpy(), (t > cut).to_numpy()
    a, b = (float(x) for x in period.split("-"))
    return (t < a).to_numpy(), ((t >= a) & (t < b)).to_numpy()


# ── 3. 피처 (① checkpoint · ③ drop_rule · ④ path_feats) ───────────────────────
def build_features(base, p, tr_mask):
    line_of = _cache["line_of"]
    lines = LINES[p["checkpoint"]]
    num_cols = [c for c in base.columns if _pat.fullmatch(c) and line_of[c] in lines]
    if p["drop_rule"] == "null99":
        rate = base.filter(pl.Series(tr_mask)).select(pl.col(num_cols).null_count()).row(0)
        n_tr = int(tr_mask.sum())
        num_cols = [c for c, k in zip(num_cols, rate) if k / n_tr < 0.99]
    X = base.select(num_cols)
    if p["path_feats"]:
        tcols = [c for c in base.columns if c.startswith("t_S") and line_of.get(c) in lines]
        path = base.select(pl.concat_str([pl.when(pl.col(c).is_not_null()).then(pl.lit(c[2:] + "-"))
                                          .otherwise(pl.lit("")) for c in tcols]).alias("path"))["path"]
        freq = path.filter(pl.Series(tr_mask)).value_counts()            # 학습 구간에서만 센 경로 빈도
        path_freq = (pl.DataFrame({"path": path}).join(freq, on="path", how="left")["count"]
                     .fill_null(0).cast(pl.Float32))
        X = X.with_columns(
            *[pl.Series(f"pass_{c[2:]}", base[c].is_not_null().cast(pl.Int8)) for c in tcols],
            pl.Series("n_stations", base.select(pl.sum_horizontal([pl.col(c).is_not_null() for c in tcols])).to_series()),
            pl.Series("duration", base.select(pl.max_horizontal(tcols) - pl.min_horizontal(tcols)).to_series()),
            path_freq.alias("path_freq"))
    return X


# ── 4. 한 번의 실험 ────────────────────────────────────────────────────────────
def run(params=None, team=None, log=True):
    """params(다섯 축 중 바꿀 것만) → 점수 사전. log=True 면 MLflow 장부에 한 줄."""
    p = {**DEFAULTS, **(params or {})}
    for k, ok in CHOICES.items():
        if p[k] not in ok:
            raise ValueError(f"{k} 는 {ok} 중 하나여야 합니다. 받은 값: {p[k]!r}")
    base = load()
    tr, ev = split_mask(base, p["period"])
    X = build_features(base, p, tr)
    y = base["Response"].to_numpy()

    tr_idx = np.flatnonzero(tr)
    s = 1.0
    if p["drop_rule"] == "neg10":                                        # 정상 부품 10%만 학습
        s = 0.1
        rng = np.random.default_rng(SEED)
        neg = tr_idx[y[tr_idx] == 0]
        tr_idx = np.sort(np.concatenate([tr_idx[y[tr_idx] == 1], rng.choice(neg, int(len(neg) * s), replace=False)]))

    Xn = X.to_numpy().astype(np.float32)
    t0 = time.time()
    model = lgb.train(LGB_PARAMS, lgb.Dataset(Xn[tr_idx], y[tr_idx], feature_name=X.columns), N_ROUNDS)
    train_sec = round(time.time() - t0, 1)
    proba = model.predict(Xn[ev])
    if s < 1:                                                            # 버린 정상 비율만큼 확률 되돌리기
        proba = s * proba / (s * proba + 1 - proba)
    yv = y[ev]

    r = float(p["cost_ratio"])
    threshold = 1.0 / r                                                  # 확률 > 1/r 이면 경보가 이득
    pred = (proba >= threshold).astype(int)
    tp = int(((pred == 1) & (yv == 1)).sum()); fp = int(((pred == 1) & (yv == 0)).sum())
    fn = int(((pred == 0) & (yv == 1)).sum())
    cost = (tp + fp) * 1 + fn * r
    no_model = yv.sum() * r
    m = {"auc": roc_auc_score(yv, proba), "ap": average_precision_score(yv, proba),
         "recall": recall_score(yv, pred, zero_division=0), "precision": precision_score(yv, pred, zero_division=0),
         "f1": f1_score(yv, pred, zero_division=0), "mcc": matthews_corrcoef(yv, pred),
         "threshold": threshold, "alerts": tp + fp, "tp": tp, "fp": fp, "fn": fn,
         "cost": cost, "cost_no_model": float(no_model), "saving": float(no_model - cost),
         "n_train": len(tr_idx), "n_eval": int(ev.sum()), "eval_defect_rate": float(yv.mean()),
         "n_features": X.width, "train_sec": train_sec}
    if log:
        _log(p, m, team, model)
    return m


def run_name(p):
    """수업 STEP 04 처럼 설정을 줄여 이어 붙인 이름. 예: up_r10_null99_path1_valid"""
    return "_".join([p["checkpoint"][:2] if p["checkpoint"] == "upstream" else "fin",
                     f"r{p['cost_ratio']:g}", p["drop_rule"], f"path{int(p['path_feats'])}", p["period"]])


# ── 5. 장부 (MLflow) ───────────────────────────────────────────────────────────
def setup_mlflow():
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    import mlflow
    # 팀 공용 서버가 있으면 MLFLOW_TRACKING_URI 로 바꿔 씀. 없으면 프로젝트 폴더의 mlflow.db
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


def _log(p, m, team, model):
    mlflow = setup_mlflow()
    with mlflow.start_run(run_name=run_name(p)):
        mlflow.log_params(p)
        mlflow.log_params({"model": "lightgbm", "n_rounds": N_ROUNDS, "seed": SEED})
        mlflow.log_metrics(m)
        mlflow.set_tags({"team": str(team or "-"), "data": data_fingerprint(), "recipe": "v1"})
        imp = sorted(zip(model.feature_name(), model.feature_importance("gain")), key=lambda x: -x[1])[:20]
        mlflow.log_dict({k: float(v) for k, v in imp}, "top20_features.json")


def ledger(filter_string=""):
    """장부 전체를 표로. 같은 설정끼리 숫자가 같은지(대차 일치)도 여기서 봄."""
    mlflow = setup_mlflow()
    df = mlflow.search_runs(experiment_names=[EXPERIMENT], filter_string=filter_string,
                            order_by=["start_time ASC"])
    if not len(df):
        return df
    keep = ["tags.team", "tags.mlflow.runName"] + [f"params.{k}" for k in DEFAULTS] + \
           [f"metrics.{k}" for k in ["auc", "ap", "precision", "recall", "tp", "fp", "fn", "saving"]]
    out = df[keep].copy()
    out.columns = [c.split(".")[-1] for c in keep]
    return out


def balance_check():
    """복식부기의 대차 일치: 설정 다섯 개가 같은 run 은 어느 팀이 돌려도 tp · fp · fn 이 같아야 함."""
    df = ledger()
    if not len(df):
        return df
    g = df.groupby(list(DEFAULTS))[["tp", "fp", "fn"]].nunique()
    bad = g[(g > 1).any(axis=1)]
    print("설정 묶음", len(g), "개 중 숫자가 어긋난 묶음", len(bad), "개")
    return bad
