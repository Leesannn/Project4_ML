"""다섯 분류 모델을 Train 으로만 학습하고 Validation 불량 F1(임계값 0.5)로 하이퍼파라미터를 고른다.
- random_state / 난수 시드는 설정하지 않는다.
- 탐색: 1단계(넓게 8개, 기본 설정 근처 + 불량 가중치 조정 포함) -> 2단계(최고 설정 주변의 미실행 이웃 3개씩 2라운드)
  최고 설정 = Validation F1 최대, 같으면 재현율 최대, 같으면 먼저 실행한 것.
- 모델별 동일 조합은 한 번만 실행(정규화된 키로 중복 제거).
- 전처리(모델별 고정, 통계는 Train 에서만 계산):
  dt/rf/et : 결측 -> (Train 열 최솟값 - 1) 로 대체, 스케일링 없음
  hgb      : 결측 그대로(모델 자체 결측 처리), 스케일링 없음
  lr       : 결측 -> Train 열 중앙값, 이후 Train 평균·표준편차로 표준화
- 각 모델의 현재 최고 후보만 joblib 로 저장(나중에 Test 평가에 그대로 사용). Test 구간은 이 스크립트에서 쓰지 않는다.
"""
import json, sys, time, traceback, warnings
from pathlib import Path
import numpy as np
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[3]          # 레포 최상위
OUT = ROOT / "results/screening/김형준"
THRESHOLD = 0.5
CW = [1, 2, 3, 5, 10, 20, "balanced"]          # 1 = 가중치 없음(None)

# 탐색 공간(순서 있는 값 목록 -> 이웃 = 한 칸 이동)
SPACE = {
    "dt": {"class_weight": CW, "max_depth": [4, 6, 8, 10, 12, 16, 20, None],
           "min_samples_leaf": [1, 5, 10, 20, 50, 100, 200]},
    "rf": {"class_weight": CW, "max_depth": [12, 16, 20, 24, None], "min_samples_leaf": [1, 2, 5, 10, 20, 50],
           "max_features": ["log2", "sqrt", 0.05], "n_estimators": [100, 200, 300]},
    "et": {"class_weight": CW, "max_depth": [12, 16, 20, 24, None], "min_samples_leaf": [1, 2, 5, 10, 20, 50],
           "max_features": ["log2", "sqrt", 0.05], "n_estimators": [100, 200, 300]},
    "lr": {"class_weight": CW, "C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    "hgb": {"class_weight": CW, "learning_rate": [0.03, 0.05, 0.1, 0.2], "max_leaf_nodes": [15, 31, 63, 127],
            "min_samples_leaf": [10, 20, 50, 100, 200], "l2_regularization": [0.0, 1.0, 10.0],
            "max_iter": [100, 200, 400]},
}
FIXED = {"dt": {}, "rf": {"n_jobs": -1}, "et": {"n_jobs": -1}, "lr": {"max_iter": 500}, "hgb": {}}


def P(model, *vals):
    return dict(zip(SPACE[model].keys(), vals))


STAGE1 = {
    "dt": [P("dt", 1, None, 1), P("dt", 1, 8, 50), P("dt", 1, 12, 20), P("dt", 3, 6, 100), P("dt", 5, 10, 50),
           P("dt", 10, 16, 20), P("dt", 20, 8, 100), P("dt", "balanced", 12, 50)],
    "rf": [P("rf", 1, None, 1, "sqrt", 100), P("rf", "balanced", None, 1, "sqrt", 100), P("rf", 3, 16, 5, "sqrt", 100),
           P("rf", 5, 20, 10, "sqrt", 100), P("rf", 10, 12, 20, "sqrt", 100), P("rf", 2, 24, 2, "sqrt", 200),
           P("rf", 3, None, 5, "log2", 100), P("rf", 5, 16, 10, 0.05, 100)],
    "et": [P("et", 1, None, 1, "sqrt", 100), P("et", "balanced", None, 1, "sqrt", 100), P("et", 3, 16, 5, "sqrt", 100),
           P("et", 5, 20, 10, "sqrt", 100), P("et", 10, 12, 20, "sqrt", 100), P("et", 2, 24, 2, "sqrt", 200),
           P("et", 3, None, 5, "log2", 100), P("et", 5, 16, 10, 0.05, 100)],
    "lr": [P("lr", 1, 1.0), P("lr", 1, 0.01), P("lr", 3, 0.1), P("lr", 5, 1.0), P("lr", 10, 0.01), P("lr", 20, 0.1),
           P("lr", "balanced", 1.0), P("lr", 5, 0.001)],
    "hgb": [P("hgb", 1, 0.1, 31, 20, 0.0, 100), P("hgb", 3, 0.1, 31, 20, 0.0, 100), P("hgb", 5, 0.05, 63, 50, 1.0, 200),
            P("hgb", 10, 0.1, 15, 100, 0.0, 200), P("hgb", 2, 0.2, 63, 20, 1.0, 100),
            P("hgb", 3, 0.05, 31, 200, 10.0, 400), P("hgb", 20, 0.1, 127, 50, 0.0, 200),
            P("hgb", "balanced", 0.03, 63, 100, 1.0, 400)],
}
REFINE_ROUNDS, REFINE_PER_ROUND = 2, 3
CLS = {"dt": DecisionTreeClassifier, "rf": RandomForestClassifier, "lr": LogisticRegression,
       "hgb": HistGradientBoostingClassifier, "et": ExtraTreesClassifier}
PREP = {"dt": "tree_fill", "rf": "tree_fill", "et": "tree_fill", "hgb": "native_nan", "lr": "median_std"}


def key(params):
    return json.dumps(params, sort_keys=True)


def sk_params(model, params):
    p = dict(params)
    w = p.pop("class_weight")
    p["class_weight"] = None if w == 1 else ("balanced" if w == "balanced" else {0: 1, 1: w})
    return {**FIXED[model], **p}


def metrics(y, prob):
    pred = prob >= THRESHOLD
    tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum()); tn = int((~pred & (y == 0)).sum())
    m = {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "notes": []}
    pos = tp + fn
    m["recall"] = tp / pos if pos else None
    if not pos:
        m["notes"].append("재현율 계산 불가: 실제 불량(TP+FN)이 0건")
    if tp + fp:
        m["precision"] = tp / (tp + fp)
    elif pos:
        m["precision"] = 0.0; m["notes"].append("불량 예측 0건 -> 정밀도·F1 = 0 으로 기록")
    else:
        m["precision"] = None; m["notes"].append("정밀도 계산 불가: 불량 예측 0건이고 실제 불량도 0건")
    den = 2 * tp + fp + fn
    m["f1"] = (2 * tp / den) if den else None
    if not den:
        m["notes"].append("F1 계산 불가: 2TP+FP+FN = 0")
    m["fpr"] = fp / (fp + tn) if fp + tn else None
    if not fp + tn:
        m["notes"].append("오탐률 계산 불가: 실제 정상(FP+TN)이 0건")
    return m


def rank_key(r):   # 클수록 좋음: F1, 재현율, 먼저 실행(-seq)
    v = r["val"]
    return (v["f1"] if v["f1"] is not None else -1, v["recall"] if v["recall"] is not None else -1, -r["seq"])


def prepare(kind, X, c1):
    """kind 에 맞는 전처리 행렬과 Train 통계를 반환."""
    tr = X[:c1]
    if kind == "native_nan":
        return X, {}
    if kind == "tree_fill":
        mn = np.nanmin(np.where(np.isnan(tr), np.inf, tr), axis=0)
        fill = np.where(np.isfinite(mn), mn - 1.0, 0.0).astype(np.float32)
        Z = X.copy()
        for j in range(Z.shape[1]):
            col = Z[:, j]; col[np.isnan(col)] = fill[j]
        return Z, {"fill": fill}
    # median_std
    med = np.nanmedian(tr, axis=0)
    med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
    Z = X.copy()
    for j in range(Z.shape[1]):
        col = Z[:, j]; col[np.isnan(col)] = med[j]
    mu = Z[:c1].mean(0, dtype=np.float64).astype(np.float32)
    sd = Z[:c1].std(0, dtype=np.float64).astype(np.float32); sd[sd == 0] = 1.0
    for j in range(Z.shape[1]):
        col = Z[:, j]; col -= mu[j]; col /= sd[j]
    return Z, {"median": med, "mean": mu, "std": sd}


def neighbors(model, center):
    """한 하이퍼파라미터를 한 칸 움직인 이웃들. 하이퍼파라미터 순서대로 번갈아 나열."""
    per = []
    for name, vals in SPACE[model].items():
        i = vals.index(center[name])
        per.append([{**center, name: vals[j]} for j in (i - 1, i + 1) if 0 <= j < len(vals)])
    out = []
    for k in range(2):
        for lst in per:
            if k < len(lst):
                out.append(lst[k])
    return out


def main():
    models = sys.argv[1:] or ["lr", "dt", "hgb", "et", "rf"]
    summ = json.loads((OUT / "split_summary.json").read_text())
    c1, c2 = summ["cuts"]
    X = np.load(OUT / "X.npy", mmap_mode="r")
    y = np.load(OUT / "y.npy")
    ytr, yva = y[:c1], y[c1:c2]
    prog = OUT / "val_progress.jsonl"
    recs = [json.loads(l) for l in prog.read_text().splitlines()] if prog.exists() else []
    log = open(OUT / "tune.log", "a")

    def say(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    cache = {}
    for model in models:
        kind = PREP[model]
        if kind not in cache:
            cache.clear()
            t0 = time.time()
            Z, stats = prepare(kind, np.asarray(X), c1)
            cache[kind] = (Z, stats)
            np.savez(OUT / f"prep_{kind}.npz", **stats)
            say(f"prep {kind} {time.time()-t0:.0f}s")
        Z, stats = cache[kind]
        Ztr, Zva = Z[:c1], Z[c1:c2]
        mine = [r for r in recs if r["model"] == model]

        def run(params, stage):
            k = key(params)
            if any(r["key"] == k for r in mine):
                return None
            seq = len(mine)
            rec = {"model": model, "seq": seq, "stage": stage, "key": k, "params": params,
                   "sk_params": {a: (str(b) if isinstance(b, dict) else b) for a, b in sk_params(model, params).items()},
                   "prep": kind}
            t1 = time.time()
            try:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    clf = CLS[model](**sk_params(model, params)).fit(Ztr, ytr)
                    prob = clf.predict_proba(Zva)[:, 1]
                rec["warnings"] = sorted({f"{x.category.__name__}: {str(x.message)[:120]}" for x in w})
                rec["status"] = "ok"; rec["val"] = metrics(yva, prob)
                if hasattr(clf, "n_iter_"):
                    rec["n_iter"] = np.asarray(clf.n_iter_).ravel().tolist()
                best = max((r for r in mine if r["status"] == "ok"), key=rank_key, default=None)
                rec["fit_sec"] = round(time.time() - t1, 1)
                if best is None or rank_key(rec) > rank_key(best):
                    joblib.dump({"model": clf, "seq": seq, "params": params, "prep": kind},
                                 OUT / f"best_{model}.joblib", compress=3)
                    rec["saved_as_best"] = True
            except Exception as e:
                rec["status"] = "fail"; rec["error"] = f"{type(e).__name__}: {e}"
                rec["traceback"] = traceback.format_exc()[-1500:]
                rec["fit_sec"] = round(time.time() - t1, 1)
            mine.append(rec); recs.append(rec)
            with prog.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            v = rec.get("val", {})
            say(f"[{model} #{seq} {stage}] {params} -> {rec['status']} F1={v.get('f1')} R={v.get('recall')} "
                f"P={v.get('precision')} TP={v.get('TP')} FP={v.get('FP')} {rec['fit_sec']}s {rec.get('error','')}")
            return rec

        for p in STAGE1[model]:
            run(p, "1_broad")
        for rnd in range(1, REFINE_ROUNDS + 1):
            if sum(r["stage"] == f"2_refine_r{rnd}" for r in mine) >= REFINE_PER_ROUND:
                continue
            ok = [r for r in mine if r["status"] == "ok"]
            if not ok:
                say(f"{model}: 성공 후보 없음, 정밀 탐색 생략"); break
            center = max(ok, key=rank_key)["params"]
            say(f"{model} refine r{rnd} center={center}")
            added = sum(r["stage"] == f"2_refine_r{rnd}" for r in mine)
            for p in neighbors(model, center):
                if added >= REFINE_PER_ROUND:
                    break
                if run(p, f"2_refine_r{rnd}") is not None:
                    added += 1
        best = max((r for r in mine if r["status"] == "ok"), key=rank_key, default=None)
        say(f"== {model} best seq={best and best['seq']} {best and best['params']} F1={best and best['val']['f1']}")
    say("all done")


if __name__ == "__main__":
    main()
