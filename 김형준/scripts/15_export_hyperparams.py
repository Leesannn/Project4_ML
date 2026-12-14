# ==============================================================================
#  팀 공유용 하이퍼파라미터 내보내기
#  scripts/15_export_hyperparams.py      .venv/bin/python scripts/15_export_hyperparams.py   (몇 초)
#
#  12·13단계와 recipe.py 에서 쓴 모델 설정값 + 시간 순 점수를 한 파일로 모읍니다.
#  학습은 다시 하지 않습니다 (점수는 logs/13_more_models.csv 에서 읽음).
#  출력: reports/hyperparams.json (컴퓨터용) · reports/hyperparams.csv (엑셀용)
# ==============================================================================
import os, sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); os.chdir(ROOT)
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import sklearn, recipe

# 13_more_models.py 와 같은 설정 (전처리 단계는 따로 적음)
MODELS = {
    "게으른 모델": (DummyClassifier(strategy="most_frequent"), "없음"),
    "결정 나무": (DecisionTreeClassifier(max_depth=5, random_state=42), "없음 (빈칸 그대로)"),
    "로지스틱 회귀": (LogisticRegression(max_iter=500),
                  "빈칸→0 채우기(SimpleImputer constant 0) → 크기 맞추기(StandardScaler) · 공부용에서 20만 개 무작위 추출(seed 42)"),
    "랜덤 포레스트": (RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=42), "없음 (빈칸 그대로)"),
    "엑스트라 트리": (ExtraTreesClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=42),
                  "빈칸→-2 채우기(SimpleImputer constant -2)"),
    "히스토그램 부스팅": (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=False,
                                                  random_state=42), "없음 (빈칸 그대로)"),
}
score = pd.read_csv("logs/13_more_models.csv").set_index("모델")

def clean(d):
    return {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in d.items()}

out = {
    "공통 조건": {
        "데이터": "Bosch train.csv 1,183,747개 (불량 0.581%)",
        "특징": "recipe.build_features, checkpoint=final, 817칸",
        "recipe 설정": recipe.DEFAULTS | {"checkpoint": "final"},
        "나누기": "시작 시각 기준 앞 80% 공부용 946,549개 / 뒤 20% 시험지 236,616개 (불량 964개)",
        "seed": recipe.SEED, "sklearn 버전": sklearn.__version__,
        "점수 기준": "시간 순 AUC · AP · 재검사 5%(11,830개) 안에서 잡은 불량 수",
    },
    "모델": [],
}
rows = []
for name, (m, prep) in MODELS.items():
    s = score.loc[name]
    entry = {"모델": name, "클래스": type(m).__name__, "전처리": prep,
             "직접 바꾼 값": clean({k: v for k, v in m.get_params().items()
                                 if v != type(m)().get_params().get(k)}),
             "전체 설정값": clean(m.get_params()),
             "시간순 AUC": float(s["시간순 AUC"]), "시간순 AP": float(s["시간순 AP"]),
             "상위5% 잡은 불량": int(s["상위5% 잡은 불량"]), "무작위 AUC (참고용, 부풀려짐)": float(s["무작위 AUC"])}
    out["모델"].append(entry)
    rows.append({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v)
                 for k, v in entry.items() if k != "전체 설정값"})

lgb = clean(recipe.LGB_PARAMS | {"num_threads": "cpu 개수", "num_boost_round": recipe.N_ROUNDS})
out["모델"].append({"모델": "LightGBM (recipe.py, 01~11단계 기본 모델)", "클래스": "lightgbm.train",
                   "전처리": "recipe.build_features 그대로", "직접 바꾼 값": lgb, "전체 설정값": lgb,
                   "참고 점수": "final 시점 AUC 0.560 / AP 0.0151 (10단계 ①기본)"})
rows.append({"모델": "LightGBM (recipe.py)", "클래스": "lightgbm.train", "전처리": "없음",
             "직접 바꾼 값": json.dumps(lgb, ensure_ascii=False), "시간순 AUC": 0.560, "시간순 AP": 0.0151})

Path("reports/hyperparams.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
pd.DataFrame(rows).to_csv("reports/hyperparams.csv", index=False, encoding="utf-8-sig")
for r in rows:
    print(f"{r['모델']:<22} AUC {r.get('시간순 AUC')}  {r['직접 바꾼 값']}")
print("\n저장: reports/hyperparams.json · reports/hyperparams.csv")
