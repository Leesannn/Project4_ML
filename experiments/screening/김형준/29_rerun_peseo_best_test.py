"""(사용: python 29_rerun_peseo_best_test.py <출력 json>. X.npy·y.npy 는 25_f1_prepare_split.py 결과)
박은서 1차 비교의 1·2위 최적 설정(HGB 후보 2, RF 후보 4)을 같은 분할의 Train으로 다시 학습해
Validation·Test 불량 F1을 잰다. 박은서 02_train.py 와 같은 규칙: 나무 계열 NaN 그대로, 임계값 0.5, random_state 없음.
분할: 김형준 25_f1_prepare_split.py 의 X.npy (행 수·불량 수가 박은서 split_info 와 같음)."""
import json, os, sys, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

D = Path(os.environ.get("SPLIT_DIR", "data/f1_model_compare"))  # 25_f1_prepare_split.py 출력
out = Path(sys.argv[1])
X = np.load(D / "X.npy", mmap_mode="r"); y = np.load(D / "y.npy")
summ = json.loads((D / "split_summary.json").read_text())
n = len(y); a, b = n * 3 // 5, n * 4 // 5
print("rows", n, "cuts", a, b, "pos", int(y[:a].sum()), int(y[a:b].sum()), int(y[b:].sum()), flush=True)

def metrics(t, p):
    tp = int(((t == 1) & p).sum()); fn = int(((t == 1) & ~p).sum()); fp = int(((t == 0) & p).sum()); tn = int(((t == 0) & ~p).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, f1=f1, recall=tp / (tp + fn), precision=(tp / (tp + fp) if tp + fp else 0.0))

models = {
    "HGB": HistGradientBoostingClassifier(learning_rate=0.1, max_iter=100, max_leaf_nodes=31, min_samples_leaf=50,
                                          l2_regularization=1.0, class_weight={0: 1, 1: 20}, early_stopping=False),
    "RF": RandomForestClassifier(n_estimators=100, max_depth=16, min_samples_leaf=10, max_features="sqrt",
                                 class_weight={0: 1, 1: 80}, n_jobs=-1),
}
Xtr = np.array(X[:a]); ytr = y[:a]
prev = json.loads(out.read_text()) if out.exists() else {}
res = {"split": {"train": [0, a], "validation": [a, b], "test": [b, n]}, "models": {}}
res["models"] = prev.get("models", {})
for name, m in models.items():
    if name in res["models"]: continue
    t0 = time.time(); m.fit(Xtr, ytr); fit = time.time() - t0
    r = {"params": {k: (str(v) if isinstance(v, dict) else v) for k, v in m.get_params().items()}, "fit_seconds": round(fit, 1)}
    for part, (i, j) in (("validation", (a, b)), ("test", (b, n))):
        p = np.concatenate([m.predict_proba(np.asarray(X[k:min(k + 100000, j)]))[:, 1] for k in range(i, j, 100000)]) >= 0.5
        r[part] = metrics(y[i:j], p)
    res["models"][name] = r
    print(name, json.dumps({k: r[k] for k in ("fit_seconds", "validation", "test")}), flush=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
print("done", flush=True)
