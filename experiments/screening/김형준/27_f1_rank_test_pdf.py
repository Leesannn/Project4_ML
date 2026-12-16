"""Validation 결과로 모델별 최적 조합·전체 순위를 확정한 뒤, 1·2위(공동 포함) 모델만 Test 에서 평가하고 PDF 를 만든다."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import joblib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parents[3]          # 레포 최상위
OUT = ROOT / "results/screening/김형준"
PDF = ROOT / "reports/김형준/제조데이터_재현율_모델비교(김형준).pdf"
spec = importlib.util.spec_from_file_location("tune", Path(__file__).resolve().parent / "26_f1_tune_five_models.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)

NAMES = {"dt": "결정나무 (DecisionTreeClassifier)", "rf": "랜덤포레스트 (RandomForestClassifier)",
         "lr": "로지스틱 회귀 (LogisticRegression)",
         "hgb": "히스토그램 그래디언트 부스팅 (HistGradientBoostingClassifier)",
         "et": "엑스트라 트리 (ExtraTreesClassifier)"}
PREP_TXT = {
    "tree_fill": "결측값 -> Train 열별 최솟값 - 1 (결측 표시용 값), 스케일링 없음",
    "native_nan": "결측값 그대로 입력(모델 내장 결측 처리), 스케일링 없음",
    "median_std": "결측값 -> Train 열별 중앙값, 이후 Train 평균·표준편차로 표준화",
}


def rank_and_select(recs):
    best = {}
    for m in ["dt", "rf", "lr", "hgb", "et"]:
        ok = [r for r in recs if r["model"] == m and r["status"] == "ok"]
        best[m] = max(ok, key=T.rank_key) if ok else None
    ranked = sorted([m for m in best if best[m]], key=lambda m: T.rank_key(best[m])[:2], reverse=True)
    ranks = {}
    for i, m in enumerate(ranked):
        prev = ranked[i - 1] if i else None
        same = prev and T.rank_key(best[m])[:2] == T.rank_key(best[prev])[:2]
        ranks[m] = ranks[prev] if same else i + 1
    return best, ranked, ranks


def apply_prep(kind, X, stats):
    Z = np.array(X, dtype=np.float32)
    if kind == "native_nan":
        return Z
    if kind == "tree_fill":
        return np.where(np.isnan(Z), stats["fill"], Z)
    Z = np.where(np.isnan(Z), stats["median"], Z)
    return (Z - stats["mean"]) / stats["std"]


def evaluate_test(best, ranked, ranks, summ):
    c1, c2 = summ["cuts"]
    X = np.load(OUT / "X.npy", mmap_mode="r")
    y = np.load(OUT / "y.npy")
    Xte, yte = X[c2:], y[c2:]
    res = {}
    for m in ranked:
        if ranks[m] > 2:
            continue
        obj = joblib.load(OUT / f"best_{m}.joblib")
        assert obj["seq"] == best[m]["seq"] and obj["params"] == best[m]["params"], (m, obj["seq"], best[m]["seq"])
        stats = dict(np.load(OUT / f"prep_{obj['prep']}.npz"))
        prob = obj["model"].predict_proba(apply_prep(obj["prep"], Xte, stats))[:, 1]
        res[m] = T.metrics(yte, prob)
        # 저장된 모델이 Validation 결과를 그대로 재현하는지 확인
        vprob = obj["model"].predict_proba(apply_prep(obj["prep"], X[c1:c2], stats))[:, 1]
        vm = T.metrics(y[c1:c2], vprob)
        res[m]["val_reproduced"] = all(vm[k] == best[m]["val"][k] for k in ("TP", "FN", "FP", "TN"))
    return res


# ---------------- PDF ----------------
pdfmetrics.registerFont(TTFont("KR", str(Path.home() / "Library/Fonts/NotoSerifKR-Regular.ttf")))
pdfmetrics.registerFont(TTFont("KRB", str(Path.home() / "Library/Fonts/NotoSerifKR-Bold.ttf")))
H1 = ParagraphStyle("h1", fontName="KRB", fontSize=17, leading=23, spaceAfter=6)
H2 = ParagraphStyle("h2", fontName="KRB", fontSize=12.5, leading=17, spaceBefore=10, spaceAfter=5,
                    textColor=colors.HexColor("#1f3a5f"))
BODY = ParagraphStyle("b", fontName="KR", fontSize=9, leading=13.5)
SMALL = ParagraphStyle("s", fontName="KR", fontSize=7.4, leading=10)
CELL = ParagraphStyle("c", fontName="KR", fontSize=7.6, leading=9.6)
CELLB = ParagraphStyle("cb", fontName="KRB", fontSize=7.6, leading=9.6)


def f(x, d=4):
    return "계산 불가" if x is None else f"{x:.{d}f}"


def pct(x):
    return "계산 불가" if x is None else f"{x*100:.2f}%"


def table(rows, widths, header=1, zebra=True):
    data = [[Paragraph(str(c), CELLB if i < header else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=header)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b9c2cc")),
          ("BACKGROUND", (0, 0), (-1, header - 1), colors.HexColor("#e4ebf3")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if zebra:
        st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f9fb")) for i in range(header + 1, len(rows), 2)]
    t.setStyle(TableStyle(st))
    return t


HGB_NOTE = {"hgb": " · 기본값 early_stopping='auto'로 조기 종료가 켜지며, Train 내부의 10%를 떼어 반복 횟수를 정함(Validation·Test 미사용)"}


def cw_txt(w):
    return "None (가중치 없음)" if w == 1 else ("'balanced'" if w == "balanced" else f"{{0: 1, 1: {w}}}")


def param_txt(model, params):
    out = []
    for k, v in params.items():
        out.append(f"class_weight={cw_txt(v)}" if k == "class_weight" else f"{k}={v}")
    fx = {k: v for k, v in T.FIXED[model].items()}
    return out, fx


def build_pdf(recs, best, ranked, ranks, test, summ):
    W = landscape(A4)[0] - 24 * mm
    doc = SimpleDocTemplate(str(PDF), pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=11 * mm, bottomMargin=11 * mm, title="제조데이터 재현율 모델비교",
                            author="4차 프로젝트")
    s = []
    s.append(Paragraph("제조 데이터 불량 분류 — 다섯 모델 자동 튜닝·순위 비교 (Validation 불량 F1 기준)", H1))
    s.append(Paragraph(
        "입력: train_numeric.csv(학습 특성 968개 + Response) · train_date.csv(시간 분할에만 사용), Id로 연결. "
        "불량 = Response=1. 판정 임계값 0.5 고정(불량 확률 ≥ 0.5 → 불량). random_state·난수 시드 미설정. "
        "모든 후보는 Train으로만 학습하고 하이퍼파라미터·순위는 Validation 결과로만 정했으며, "
        "순위 확정 후 1·2위 모델만 Test에서 한 번 평가했습니다. 아래 수치는 모두 이번 실행에서 실제 측정한 값입니다.", BODY))

    # 1. 데이터와 분할
    s.append(Paragraph("1. 데이터와 분할 요약 (시간순 60:20:20)", H2))
    ex = summ["excluded_no_time"]
    s.append(Paragraph(
        f"원본 {summ['source_rows_numeric']:,}행. 기준 시각(날짜 열 1,156개 중 결측이 아닌 가장 늦은 값)이 없는 "
        f"<b>{ex['rows']:,}행 제외 (그중 불량 {ex['defects']:,}행)</b>. 남은 {summ['used_rows']:,}행을 (기준 시각, Id) "
        "오름차순 정렬 후 앞 60% Train, 다음 20% Validation, 마지막 20% Test로 고정했습니다. "
        "기준 시각은 원본 데이터의 익명화된 시간 단위입니다.", BODY))
    rows = [["구간", "행 수", "불량 건수", "불량 비율", "기준 시각 범위(최소 ~ 최대)"]]
    for k in ["Train", "Validation", "Test"]:
        p = summ["parts"][k]
        rows.append([k, f"{p['rows']:,}", f"{p['defects']:,}", pct(p["defect_rate"]),
                     f"{p['time_min']:.2f} ~ {p['time_max']:.2f}"])
    s.append(table(rows, [W * .14, W * .16, W * .16, W * .16, W * .38]))
    s.append(Paragraph("※ 구간 경계에서 기준 시각이 같은 제품은 Id 순서로 나뉘므로, 인접 구간의 최대·최소 시각이 같을 수 있습니다.", SMALL))

    # 2. 순위표
    s.append(Paragraph("2. 다섯 모델의 Validation 순위표 (모델별 최적 조합)", H2))
    s.append(Paragraph("순위 = 반올림 전 Validation 불량 F1 내림차순, 같으면 재현율 내림차순, 둘 다 같으면 공동 순위. "
                       "모델별 최적 조합 = F1 최대 → 재현율 최대 → 먼저 실행한 후보.", BODY))
    rows = [["순위", "모델", "불량 F1", "재현율", "정밀도", "오탐률(FPR)", "TP", "FN", "FP", "TN", "최적 후보 번호"]]
    for m in ranked:
        v = best[m]["val"]
        rows.append([ranks[m], NAMES[m], f(v["f1"]), f(v["recall"]), f(v["precision"]), f(v["fpr"]),
                     f"{v['TP']:,}", f"{v['FN']:,}", f"{v['FP']:,}", f"{v['TN']:,}", f"#{best[m]['seq']}"])
    for m in [m for m in NAMES if not best[m]]:
        rows.append(["순위 없음", NAMES[m], "측정 실패", "", "", "", "", "", "", "", "성공 후보 없음"])
    s.append(table(rows, [W * .06, W * .30, W * .07, W * .07, W * .07, W * .08, W * .06, W * .06, W * .07, W * .09, W * .07]))
    notes = [f"{NAMES[m]}: {'; '.join(best[m]['val']['notes'])}" for m in ranked if best[m]["val"]["notes"]]
    for n in notes:
        s.append(Paragraph("※ " + n, SMALL))

    # 3. 1·2위 상세
    s.append(PageBreak())
    s.append(Paragraph("3. 1·2위 모델 상세 (Validation vs 최종 Test)", H2))
    s.append(Paragraph("Test 평가는 Validation 순위·설정을 확정한 뒤, Train으로 학습해 저장해 둔 바로 그 모델과 같은 전처리를 "
                       "그대로 적용해 수행했습니다(재학습 없음). 순위와 하이퍼파라미터는 Validation에서 확정한 값입니다.", BODY))
    for m in [m for m in ranked if ranks[m] <= 2]:
        b, v, te = best[m], best[m]["val"], test[m]
        s.append(Spacer(1, 4))
        s.append(Paragraph(f"<b>{ranks[m]}위 — {NAMES[m]}</b>", BODY))
        rows = [["구분", "불량 F1", "재현율", "정밀도", "오탐률(FPR)", "TP", "FN", "FP", "TN"]]
        for nm, mm_ in [("Validation", v), ("Test", te)]:
            rows.append([nm, f(mm_["f1"]), f(mm_["recall"]), f(mm_["precision"]), f(mm_["fpr"]),
                         f"{mm_['TP']:,}", f"{mm_['FN']:,}", f"{mm_['FP']:,}", f"{mm_['TN']:,}"])
        s.append(table(rows, [W * .14, W * .1, W * .1, W * .1, W * .12, W * .1, W * .1, W * .12, W * .12]))
        tuned, fixed = param_txt(m, b["params"])
        fixed_txt = ", ".join(f"{k}={v_}" for k, v_ in fixed.items()) or "없음"
        rows = [["항목", "값"],
                ["탐색으로 정한 하이퍼파라미터", ", ".join(tuned)],
                ["고정한 설정", fixed_txt + " (나머지는 scikit-learn 기본값, random_state 미설정)" + HGB_NOTE.get(m, "")],
                ["전처리", PREP_TXT[b["prep"]]],
                ["판정 임계값", "0.5 (불량 확률 ≥ 0.5 → 불량)"],
                ["학습 시간 / 경고", f"{b['fit_sec']}초 / " + ("; ".join(b.get("warnings", [])) or "없음")]]
        if te["notes"]:
            rows.append(["Test 지표 비고", "; ".join(te["notes"])])
        rows.append(["저장 모델 재현 확인", "Validation 혼동행렬 재현됨" if te.get("val_reproduced") else "재현 불일치 — 확인 필요"])
        s.append(table(rows, [W * .22, W * .78], zebra=False))

    # 4. 탐색 기록
    s.append(PageBreak())
    s.append(Paragraph("4. 모델별 탐색 기록", H2))
    s.append(Paragraph(
        f"방법: ① 넓은 탐색 — 서로 다른 설정 8개(기본 설정에 가까운 후보, 불량 클래스 가중치를 조정한 후보 포함). "
        f"② 정밀 탐색 — 그때까지 최고(F1 → 재현율 → 먼저 실행) 설정을 중심으로 하이퍼파라미터 하나를 한 칸씩 바꾼 "
        f"미실행 조합을 라운드당 최대 {T.REFINE_PER_ROUND}개씩 {T.REFINE_ROUNDS}라운드 추가 학습(실행하지 않은 이웃이 부족하면 그만큼 적게 추가). 같은 조합은 한 번만 실행. "
        "class_weight 값 w는 {0: 1, 1: w}(불량 1건을 정상 w건만큼 중요하게) 를 뜻하며 1은 가중치 없음입니다.", BODY))
    rows = [["모델", "탐색한 하이퍼파라미터와 범위(후보 값)", "고정 설정", "시도", "성공", "실패"]]
    for m in ["dt", "rf", "lr", "hgb", "et"]:
        mr = [r for r in recs if r["model"] == m]
        rng = "<br/>".join(f"{k}: " + " / ".join(cw_txt(x) if k == 'class_weight' else str(x) for x in vals)
                           for k, vals in T.SPACE[m].items())
        fx = ", ".join(f"{k}={v}" for k, v in T.FIXED[m].items()) or "없음"
        rows.append([NAMES[m], rng, fx, len(mr), sum(r["status"] == "ok" for r in mr),
                     sum(r["status"] == "fail" for r in mr)])
    s.append(table(rows, [W * .2, W * .56, W * .1, W * .045, W * .045, W * .05]))
    fails = [r for r in recs if r["status"] == "fail"]
    s.append(Spacer(1, 4))
    if fails:
        s.append(Paragraph("실패한 조합", BODY))
        rows = [["모델", "후보", "설정", "실패 사유"]] + [[NAMES[r["model"]], f"#{r['seq']}", json.dumps(r["params"]),
                                                     r["error"][:300]] for r in fails]
        s.append(table(rows, [W * .2, W * .06, W * .37, W * .37]))
    else:
        s.append(Paragraph("실패한 조합: 없음 (모든 시도가 학습·Validation 예측까지 정상 완료)", BODY))

    s.append(PageBreak())
    s.append(Paragraph("부록. 전체 후보 Validation 결과 (실행 순서)", H2))
    rows = [["모델", "#", "단계", "설정", "F1", "재현율", "정밀도", "FPR", "TP", "FP", "초"]]
    for m in ["dt", "rf", "lr", "hgb", "et"]:
        for r in [r for r in recs if r["model"] == m]:
            v = r.get("val") or {}
            star = " ★" if best[m] and r["seq"] == best[m]["seq"] else ""
            st = {"1_broad": "넓게"}.get(r["stage"], r["stage"].replace("2_refine_r", "정밀 R"))
            ps = ", ".join(f"cw={cw_txt(x)}" if k == "class_weight" else f"{k}={x}" for k, x in r["params"].items())
            rows.append([m.upper() + star, r["seq"], st, ps, f(v.get("f1")) if v else "실패", f(v.get("recall")) if v else "",
                         f(v.get("precision")) if v else "", f(v.get("fpr")) if v else "", v.get("TP", ""),
                         v.get("FP", ""), r["fit_sec"]])
    s.append(table(rows, [W * .06, W * .03, W * .05, W * .46, W * .06, W * .06, W * .06, W * .06, W * .05, W * .06, W * .05]))
    s.append(Paragraph("★ = 해당 모델의 최적 조합. 단계 '넓게' = 넓은 탐색, '정밀 R1/R2' = 정밀 탐색 라운드.", SMALL))

    def footer(c, d):
        c.setFont("KR", 7); c.setFillColor(colors.grey)
        c.drawRightString(landscape(A4)[0] - 12 * mm, 6 * mm, f"{d.page}")
    doc.build(s, onFirstPage=footer, onLaterPages=footer)


def main():
    recs = [json.loads(l) for l in (OUT / "val_progress.jsonl").read_text().splitlines()]
    summ = json.loads((OUT / "split_summary.json").read_text())
    best, ranked, ranks = rank_and_select(recs)
    (OUT / "ranking.json").write_text(json.dumps(
        [{"rank": ranks[m], "model": m, "seq": best[m]["seq"], "params": best[m]["params"], "val": best[m]["val"]}
         for m in ranked], indent=1, ensure_ascii=False))
    test = evaluate_test(best, ranked, ranks, summ)
    (OUT / "test_top.json").write_text(json.dumps(test, indent=1, ensure_ascii=False))
    print(json.dumps({m: {"rank": ranks[m], "val_f1": best[m]["val"]["f1"]} for m in ranked}, indent=1))
    print(json.dumps(test, indent=1, ensure_ascii=False))
    build_pdf(recs, best, ranked, ranks, test, summ)
    print("PDF:", PDF)


if __name__ == "__main__":
    main()
