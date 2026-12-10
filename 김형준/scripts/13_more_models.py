# ==============================================================================
#  모델 6종 비교 — 같은 문제, 같은 시험지, 같은 채점
#  scripts/13_more_models.py      .venv/bin/python scripts/13_more_models.py   (약 10분)
#
#  12_sklearn_validation.py 의 결정 나무 · 랜덤 포레스트에 3종을 더함
#    로지스틱 회귀       : 칸마다 가중치를 곱해 더한 점수로 판단 (빈칸 채우기 + 크기 맞추기 필요)
#    엑스트라 트리       : 랜덤 포레스트보다 더 무작위로 자르는 나무 숲
#    히스토그램 부스팅   : 앞 나무가 틀린 부품을 다음 나무가 집중해서 고쳐 가는 방식
#  각 모델을 두 번 채점: 시간 순 분할(진짜 실력) / 무작위 분할(수업 방식, 부풀려진 값)
# ==============================================================================
import sys, os, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); os.chdir(ROOT)
import numpy as np, pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
import recipe

base = recipe.load()
y = base["Response"].to_numpy()
tr, te = recipe.split_mask(base, "valid")
X = recipe.build_features(base, {**recipe.DEFAULTS, "checkpoint": "final"}, tr).to_numpy().astype(np.float32)
rng = np.random.default_rng(42)

MODELS = {
    "게으른 모델": lambda: DummyClassifier(strategy="most_frequent"),
    "결정 나무": lambda: DecisionTreeClassifier(max_depth=5, random_state=42),
    "로지스틱 회귀": lambda: make_pipeline(SimpleImputer(strategy="constant", fill_value=0), StandardScaler(),
                                       LogisticRegression(max_iter=500)),
    "랜덤 포레스트": lambda: RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=42),
    "엑스트라 트리": lambda: make_pipeline(SimpleImputer(strategy="constant", fill_value=-2),
                                       ExtraTreesClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=42)),
    "히스토그램 부스팅": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                         early_stopping=False, random_state=42),
}
SAMPLE = {"로지스틱 회귀": 200_000}        # 로지스틱은 공부용에서 20만 개만 뽑아 공부 (수업과 같은 방식, 시간 절약)

def run(name, Xa, ya, Xb, yb):
    idx = np.arange(len(ya))
    if name in SAMPLE:
        idx = np.sort(rng.choice(idx, SAMPLE[name], replace=False))
    t0 = time.time()
    m = MODELS[name]().fit(Xa[idx], ya[idx])
    sec = time.time() - t0
    p = m.predict_proba(Xb)[:, 1]
    o = np.argsort(-p, kind="stable"); n5 = int(len(p) * 0.05)
    return {"AUC": roc_auc_score(yb, p) if p.std() > 0 else 0.5,
            "AP": average_precision_score(yb, p),
            "상위5% 잡은 불량": int(yb[o[:n5]].sum()), "불량 수": int(yb.sum()),
            "0.5 넘는 부품": int((p >= 0.5).sum()), "공부 초": round(sec)}

Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
rows = []
for name in MODELS:
    a = run(name, X[tr], y[tr], X[te], y[te])
    b = run(name, Xr_tr, yr_tr, Xr_te, yr_te)
    rows.append({"모델": name, "시간순 AUC": round(a["AUC"], 3), "시간순 AP": round(a["AP"], 4),
                 "상위5% 잡은 불량": a["상위5% 잡은 불량"], "시험 불량": a["불량 수"],
                 "0.5 넘는 부품": a["0.5 넘는 부품"], "공부 초": a["공부 초"],
                 "무작위 AUC": round(b["AUC"], 3), "무작위 AP": round(b["AP"], 4)})
    print(rows[-1], flush=True)
R = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print("\n" + R.to_string(index=False))
R.to_csv("logs/13_more_models.csv", index=False, encoding="utf-8-sig")
