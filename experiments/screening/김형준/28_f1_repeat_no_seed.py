"""모델별 최적 설정(ranking.json)을 random_state 없이 N번 다시 학습해 Validation F1 흔들림과 순위 안정성을 본다.
- 학습은 Train 으로만, 전처리는 26번과 동일(Train 통계).
- Validation 지표는 5개 모델 모두, Test 지표는 확정 순위 1·2위 모델만 기록(보조 분석, 순위·설정은 바꾸지 않음).
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]          # 레포 최상위
OUT = ROOT / "results/screening/김형준"
spec = importlib.util.spec_from_file_location("tune", Path(__file__).resolve().parent / "26_f1_tune_five_models.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5


def main():
    ranking = json.loads((OUT / "ranking.json").read_text())
    summ = json.loads((OUT / "split_summary.json").read_text())
    c1, c2 = summ["cuts"]
    X = np.load(OUT / "X.npy", mmap_mode="r"); y = np.load(OUT / "y.npy")
    prog = OUT / "repeat_progress.jsonl"
    done = [json.loads(l) for l in prog.read_text().splitlines()] if prog.exists() else []
    order = sorted(ranking, key=lambda r: T.PREP[r["model"]])          # 같은 전처리끼리 묶어 실행
    cache = {}
    for r in order:
        m, params = r["model"], r["params"]
        kind = T.PREP[m]
        if kind not in cache:
            cache.clear(); cache[kind] = T.prepare(kind, np.asarray(X), c1)[0]
        Z = cache[kind]
        for rep in range(N):
            if any(d["model"] == m and d["rep"] == rep for d in done):
                continue
            t0 = time.time()
            clf = T.CLS[m](**T.sk_params(m, params)).fit(Z[:c1], y[:c1])
            rec = {"model": m, "rep": rep, "params": params,
                   "val": T.metrics(y[c1:c2], clf.predict_proba(Z[c1:c2])[:, 1])}
            if r["rank"] <= 2:
                rec["test"] = T.metrics(y[c2:], clf.predict_proba(Z[c2:])[:, 1])
            rec["sec"] = round(time.time() - t0, 1)
            done.append(rec)
            with prog.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{m} rep{rep}] valF1={rec['val']['f1']:.4f} R={rec['val']['recall']:.4f}"
                  + (f" testF1={rec['test']['f1']:.4f}" if "test" in rec else "") + f" {rec['sec']}s", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
