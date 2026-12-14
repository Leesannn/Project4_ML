# ==============================================================================
#  사이킷런으로 학습하고 검증하기 — Bosch 불량 데이터, 처음부터 차근차근
#  scripts/12_sklearn_validation.py      .venv/bin/python scripts/12_sklearn_validation.py   (약 3분)
#
#  비유: 문제집(공부용)으로 공부 → 시험지(처음 보는 부품)를 풂 → 정답지로 채점
#    X = 문제 (부품의 측정값·공정 기록)        y = 정답 (Response: 1 불량 / 0 정상)
#  사이킷런의 모든 모델은 같은 세 동작을 씀
#    model.fit(X_공부, y_공부)        공부하기
#    model.predict_proba(X_시험)      시험 풀기 (불량일 확률을 냄)
#    metrics(y_정답, 예측)            채점하기
# ==============================================================================
import sys, os, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); os.chdir(ROOT)
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score, recall_score,
                             roc_auc_score, average_precision_score)
import recipe

def line(t): print(f"\n{'=' * 70}\n{t}\n{'=' * 70}", flush=True)

# %% [1] 데이터 준비: 문제(X)와 정답(y)
base = recipe.load()
y = base["Response"].to_numpy()
tr, te = recipe.split_mask(base, "valid")                 # 시작 시각 앞 80% = 공부용, 뒤 20% = 시험지
X = recipe.build_features(base, {**recipe.DEFAULTS, "checkpoint": "final"}, tr).to_numpy().astype(np.float32)
X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]
line("[1] 문제와 정답 나누기")
print(f"문제 한 개에 들어 있는 칸(특징) 수: {X.shape[1]}")
print(f"공부용: 부품 {len(y_tr):,}개, 그중 불량 {y_tr.sum():,}개 ({y_tr.mean():.3%})")
print(f"시험지: 부품 {len(y_te):,}개, 정답지 속 불량 {y_te.sum():,}개 ({y_te.mean():.3%})")

def grade(name, proba, th=0.5):
    pred = (proba >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    print(f"\n[{name}] 기준 {th}")
    print(f"  정확도 {accuracy_score(y_te, pred):.2%}")
    print(f"  불량을 불량이라 맞힘 {tp:,} | 불량을 놓침 {fn:,} | 정상을 불량이라 오해 {fp:,} | 정상을 정상이라 맞힘 {tn:,}")
    print(f"  정밀도 {precision_score(y_te, pred, zero_division=0):.1%} · 재현율 {recall_score(y_te, pred):.1%}")
    if len(np.unique(proba)) > 1:
        print(f"  AUC {roc_auc_score(y_te, proba):.3f} · AP {average_precision_score(y_te, proba):.4f}")

# %% [2] 게으른 모델: 무조건 "정상"이라고 답함
line("[2] 게으른 모델 (DummyClassifier) — 아무것도 안 배우고 무조건 정상")
dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
grade("게으른 모델", dummy.predict_proba(X_te)[:, 1])

# %% [3] 결정 나무: 스무고개처럼 질문을 이어 가며 판단
line("[3] 결정 나무 (DecisionTreeClassifier, 질문 깊이 5)")
t0 = time.time()
tree = DecisionTreeClassifier(max_depth=5, random_state=42).fit(X_tr, y_tr)
print(f"공부 시간 {time.time() - t0:.0f}초")
p_tree = tree.predict_proba(X_te)[:, 1]
grade("결정 나무", p_tree)

# %% [4] 랜덤 포레스트: 나무 50그루의 다수결
line("[4] 랜덤 포레스트 (RandomForestClassifier, 나무 50그루, 깊이 12)")
t0 = time.time()
rf = RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=42).fit(X_tr, y_tr)
print(f"공부 시간 {time.time() - t0:.0f}초")
p_rf = rf.predict_proba(X_te)[:, 1]
grade("랜덤 포레스트", p_rf)
print(f"\n  시험지 부품의 불량 확률 분포: 최대 {p_rf.max():.3f} · 0.5 넘는 부품 {(p_rf >= 0.5).sum()}개 · "
      f"0.1 넘는 부품 {(p_rf >= 0.1).sum()}개")

# %% [5] 기준(문턱)을 바꿔 보기
line("[5] 기준을 낮추면? (확률이 기준 이상이면 '불량'이라고 경보)")
print(f"{'기준':>6} | {'경보 수':>7} | {'맞힌 불량':>8} | {'놓친 불량':>8} | {'정밀도':>6} | {'재현율':>6}")
for th in [0.5, 0.2, 0.1, 0.05, 0.02, 0.01]:
    pred = p_rf >= th; tp = int((pred & (y_te == 1)).sum()); n = int(pred.sum())
    print(f"{th:>6} | {n:>7,} | {tp:>8,} | {int(y_te.sum()) - tp:>8,} | {tp / max(n, 1):>6.1%} | {tp / y_te.sum():>6.1%}")

# %% [6] 커닝 주의: 무작위로 나누면 점수가 부풀려짐
line("[6] 무작위로 섞어서 나누면? (train_test_split, 수업 방식)")
Xa, ya = X, y
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xa, ya, test_size=0.2, stratify=ya, random_state=42)
rf2 = RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=42).fit(Xr_tr, yr_tr)
pr2 = rf2.predict_proba(Xr_te)[:, 1]
print(f"  무작위 분할 AUC {roc_auc_score(yr_te, pr2):.3f} · AP {average_precision_score(yr_te, pr2):.4f}")
print(f"  시간 순 분할 AUC {roc_auc_score(y_te, p_rf):.3f} · AP {average_precision_score(y_te, p_rf):.4f}   ← 같은 모델, 같은 설정")

# %% [7] 여러 번 시험 보기: 시간 순 교차 검증
line("[7] 시간 순 교차 검증 (TimeSeriesSplit 4번) — 결정 나무 깊이 5")
order = np.argsort(base["t_start"].to_numpy(), kind="stable")
Xs, ys = X[order], y[order]
for k, (a, b) in enumerate(TimeSeriesSplit(n_splits=4).split(Xs), 1):
    m = DecisionTreeClassifier(max_depth=5, random_state=42).fit(Xs[a], ys[a])
    p = m.predict_proba(Xs[b])[:, 1]
    print(f"  {k}회차: 공부 {len(a):>9,}개 → 시험 {len(b):>7,}개 (불량 {ys[b].sum():>4}) · AUC {roc_auc_score(ys[b], p):.3f}")
print("\n끝")
