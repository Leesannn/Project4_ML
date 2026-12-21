"""L3 중간(l3_mid) 지점 모델 학습: L3 진입 때와 같은 두 모델·같은 설정.

- HistGB #05 (experiments/top_two/pre_l3 의 1위 설정, 빈칸 NaN 그대로)
- 랜덤포레스트 #03 · NaN 유지 (experiments/top_two/pre_l3/rf_nan 과 같은 설정)
두 모델 모두 random_state=42. Train 으로 학습, Validation 으로 비교·재검사 기준 점수(상위 5%)를 정하고,
Test(train 파일의 마지막 20% 구간)는 마지막에 한 번만 채점한다. Kaggle test 파일은 쓰지 않는다.
비교용으로 운영 중인 L3 진입 모델(pre-l3 HistGB #05, 723열)이 같은 부품을 L3 진입 시점 입력으로 채점한 결과도 남긴다.

    python experiments/top_two/l3_mid/train.py --prepared data/l3_mid --output data/l3_mid/run-001
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[3]
ENTRY_MODEL = REPO / "results/top_two/pre-l3-histgb-05-rf-03/models/hist-5.joblib"
SEED = 42
THRESHOLD = 0.5
RATE = 0.05
MODELS = {
    "histgb": (HistGradientBoostingClassifier, dict(
        class_weight={0: 1, 1: 10}, learning_rate=0.09, max_leaf_nodes=38, min_samples_leaf=80,
        l2_regularization=0.3, max_iter=180, random_state=SEED)),
    "random_forest": (RandomForestClassifier, dict(
        class_weight={0: 1, 1: 18}, max_depth=13, min_samples_leaf=17, max_features=40,
        n_estimators=80, n_jobs=4, random_state=SEED)),
}


def scores_of(model, x, batch=50_000):
    return np.concatenate([model.predict_proba(x[i:i + batch])[:, 1] for i in range(0, len(x), batch)])


def top_rate_threshold(scores, rate=RATE):
    """tools/top5_threshold.py 와 같은 규칙: 점수 높은 순 상위 rate(올림) 마지막 부품의 점수."""
    k = max(1, int(np.ceil(len(scores) * rate)))
    return float(np.sort(scores)[::-1][k - 1])


def metrics(y, s, recheck_threshold):
    out = {"rows": int(len(y)), "positive": int(y.sum())}
    for name, cut in (("at_0_5", THRESHOLD), ("recheck", recheck_threshold)):
        flag = s >= cut
        tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
        fn = int(y.sum()) - tp
        precision = tp / max(1, tp + fp); recall = tp / max(1, tp + fn)
        out[name] = dict(threshold=round(cut, 6), flagged=int(flag.sum()), tp=tp, fp=fp, fn=fn,
                         precision=round(precision, 4), recall=round(recall, 4),
                         f1=round(2 * precision * recall / max(1e-12, precision + recall), 4))
    out["average_precision"] = round(float(average_precision_score(y, s)), 5)
    out["roc_auc"] = round(float(roc_auc_score(y, s)), 4)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=REPO / "data" / "l3_mid")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    split = json.loads((args.prepared / "split.json").read_text(encoding="utf-8"))["splits"]
    y = np.load(args.prepared / "response.npy")
    x = np.load(args.prepared / "x_l3_mid.npy", mmap_mode="r")
    part = {k: slice(v["start"], v["stop"]) for k, v in split.items()}
    x_train = np.asarray(x[part["Train"]]); y_train = y[part["Train"]]
    used = np.flatnonzero(np.isfinite(x_train).any(axis=0))
    report = {"used_columns": int(len(used)), "split": split, "seed": SEED, "rate": RATE, "sklearn": sklearn.__version__, "models": {}}

    for name in args.models:
        cls, params = MODELS[name]
        began = time.perf_counter()
        # L3 중간 이후 스테이션 열은 이 지점에서 항상 비어 있다. HistGB 는 Train 이 전부 NaN 인 열에서
        # 오류가 나므로, 968열을 그대로 받되 값이 있는 열만 모델에 넘기는 단계를 앞에 붙인다.
        # (서빙은 n_features_in_ = 968 로 보고 968열을 넘기면 된다.)
        model = Pipeline([
            ("observed_columns", ColumnTransformer([("keep", "passthrough", used)], remainder="drop")),
            ("model", cls(**params)),
        ]).fit(x_train, y_train)
        seconds = round(time.perf_counter() - began, 1)
        path = args.output / f"{name}-l3-mid.joblib"
        joblib.dump(model, path)
        s_val = scores_of(model, np.asarray(x[part["Validation"]]))
        cut = top_rate_threshold(s_val)
        s_test = scores_of(model, np.asarray(x[part["Test"]]))
        report["models"][name] = {
            "params": {k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()}) for k, v in params.items()},
            "fit_seconds": seconds, "fitted_iterations": int(getattr(model[-1], "n_iter_", 0)) or None,
            "artifact": {"filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
            "recheck_threshold": round(cut, 6),
            "Validation": metrics(y[part["Validation"]], s_val, cut),
            "Test": metrics(y[part["Test"]], s_test, cut),
        }
        print(name, json.dumps(report["models"][name], ensure_ascii=False), flush=True)
    del x_train

    # 비교: 운영 중인 L3 진입 모델이 같은 부품을 L3 진입 시점 입력(723열)으로 채점
    xe = np.load(args.prepared / "x_l3_entry.npy", mmap_mode="r")
    entry = joblib.load(ENTRY_MODEL)
    s_val = scores_of(entry, np.asarray(xe[part["Validation"]]))
    s_test = scores_of(entry, np.asarray(xe[part["Test"]]))
    cut = top_rate_threshold(s_val)
    report["l3_entry_reference"] = {
        "model": "pre-l3 HistGB #05 (bosch-l3-risk v1 champion과 같은 설정·파일)",
        "note": "이 모델의 학습 구간(L3 진입 시각 ~1010.67)은 여기 Validation 시작과 겹칠 수 있음",
        "recheck_threshold": round(cut, 6),
        "Validation": metrics(y[part["Validation"]], s_val, cut),
        "Test": metrics(y[part["Test"]], s_test, cut),
    }
    (args.output / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["l3_entry_reference"], ensure_ascii=False))


if __name__ == "__main__":
    main()
