"""박은서 모델 비교 1·2위(HistGB 후보 2, 랜덤포레스트 후보 4)의 Test 최종 평가.

사용법: python 03_test_eval.py <cache 폴더> [--refit]
- 기본: 02_train.py가 저장한 best_HGB.joblib, best_RF.joblib을 그대로 불러온다.
- --refit: 저장된 모델이 없을 때만 쓴다. 같은 설정으로 Train에서 한 번 다시 학습한다.
불량 확률 0.5 이상이면 불량. Test는 모델마다 한 번만 평가하고, 결과 파일이 있으면 다시 돌리지 않는다.
"""
import sys, json, time, platform
from pathlib import Path
import numpy as np, joblib, sklearn
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

work = Path(__file__).resolve().parent
src = work   # split_info.json, results_*.jsonl이 있는 폴더 (01, 02와 같은 폴더)
BEST = {"HGB": 2, "RF": 4}


class Preproc:
    """저장된 joblib을 읽는 데 필요한 정의. 나무 계열은 결측(NaN)을 그대로 쓴다."""
    def __init__(s, name): s.name = name
    def fit(s, X): return s
    def transform(s, X):
        assert s.name in BEST
        return X


def metrics(y, p):
    pred = p >= 0.5
    tp = int(((y == 1) & pred).sum()); fn = int(((y == 1) & ~pred).sum())
    fp = int(((y == 0) & pred).sum()); tn = int(((y == 0) & ~pred).sum())
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, f1=2*tp/(2*tp+fp+fn), recall=tp/(tp+fn),
                precision=tp/(tp+fp) if tp+fp else 0.0, fpr=fp/(fp+tn))


def main():
    cache = Path(sys.argv[1]); refit = "--refit" in sys.argv
    out = work / "test_result.json"
    if out.exists(): sys.exit("이미 평가한 결과가 있어 다시 돌리지 않습니다: test_result.json")
    info = json.load(open(src / "split_info.json", encoding="utf-8"))
    load = lambda k: (np.load(cache / f"X_{k}.npy"), np.load(cache / f"y_{k}.npy"))
    models, res = {}, {}
    for name, no in BEST.items():
        rec = [json.loads(l) for l in open(src / f"results_{name}.jsonl", encoding="utf-8")]
        rec = next(r for r in rec if r["no"] == no)
        if refit:
            Xtr, ytr = load("train"); p = dict(rec["params"]); p["class_weight"] = {0: 1, 1: p["class_weight"]}
            m = (HistGradientBoostingClassifier(**p, early_stopping=False) if name == "HGB"
                 else RandomForestClassifier(**p, n_jobs=-1)).fit(Xtr, ytr)
            del Xtr
            joblib.dump(m, work / f"refit_{name}.joblib")
        else:
            b = joblib.load(cache / f"best_{name}.joblib")
            assert b["no"] == no and b["params"] == rec["params"], f"{name}: 저장된 모델이 후보 {no}이 아님"
            m = b["model"]
        models[name] = m; res[name] = dict(candidate=no, params=rec["params"], recorded_validation={k: rec[k] for k in ("TP","FN","FP","TN","f1","recall","precision")})
    for split in ("val", "test"):
        X, y = load(split); s = info["splits"][split]
        assert (len(y), int(y.sum())) == (s["rows"], s["defects"]), f"{split} 분할이 원래 기록과 다름"
        for name, m in models.items():
            p = m.predict_proba(X)[:, list(m.classes_).index(1)]
            r = metrics(y, p); res[name][split] = r; print(name, split, r, flush=True)
            if split == "val" and not refit:
                old = res[name]["recorded_validation"]
                if any(r[k] != old[k] for k in ("TP","FN","FP","TN")):
                    sys.exit(f"{name}: Validation이 원래 기록과 달라 Test 평가 전에 멈춤. 기록 {old}")
        del X
    json.dump(dict(mode="refit" if refit else "saved_model", threshold=0.5, evaluated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                   python=platform.python_version(), sklearn=sklearn.__version__, test_split=info["splits"]["test"], models=res),
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__": main()
