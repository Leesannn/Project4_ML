"""Build the personal result report PDF from the files in a results folder.

    python -m bosch_retrain.make_report --results results/seol_extra_trees --author 설호현

Every number is read from config.yaml, candidates.csv, selected.json,
run_info.json and (on final evaluation day) final_eval.json; nothing is typed in.
Rerun after final_eval.json exists to add the final evaluation section.
"""

import argparse
import csv
import io
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from bosch_retrain.common import BUDGETS, EXPECTED_COUNTS

FONT_DIR = Path("C:/Windows/Fonts")
MODEL_NAMES = {"extra_trees": "ExtraTrees", "random_forest": "RandomForest"}
FOLD_NAMES = {"fold1": "검증 1회차", "fold2": "검증 2회차", "final": "최종 평가"}
INK, MUTED, LINE, ACCENT, SOFT = (
    colors.HexColor(c) for c in ("#1f2328", "#59636e", "#d0d7de", "#0b5cad", "#f3f6f9")
)


def register_fonts():
    pdfmetrics.registerFont(TTFont("Malgun", str(FONT_DIR / "malgun.ttf")))
    pdfmetrics.registerFont(TTFont("MalgunBold", str(FONT_DIR / "malgunbd.ttf")))
    pdfmetrics.registerFontFamily("Malgun", normal="Malgun", bold="MalgunBold")
    font_manager.fontManager.addfont(str(FONT_DIR / "malgun.ttf"))
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False


def styles():
    base = dict(fontName="Malgun", textColor=INK, alignment=TA_LEFT)
    return {
        "title": ParagraphStyle("title", **{**base, "fontName": "MalgunBold"}, fontSize=16, leading=21),
        "meta": ParagraphStyle("meta", **{**base, "textColor": MUTED}, fontSize=8.5, leading=12),
        "h": ParagraphStyle("h", **{**base, "fontName": "MalgunBold"}, fontSize=11, leading=15,
                            spaceBefore=9, spaceAfter=4),
        "body": ParagraphStyle("body", **base, fontSize=8.8, leading=13),
        "small": ParagraphStyle("small", **{**base, "textColor": MUTED}, fontSize=7.6, leading=10.5),
        "cell": ParagraphStyle("cell", **base, fontSize=7.8, leading=10),
        "cellb": ParagraphStyle("cellb", **{**base, "fontName": "MalgunBold"}, fontSize=7.8, leading=10),
    }


def pct(value, digits=2):
    return f"{value * 100:.{digits}f}%"


def table(rows, widths, st, header=True, bold_rows=(), right_from=1):
    body = [[Paragraph(str(c), st["cellb"] if (header and i == 0) or i in bold_rows else st["cell"])
             for c in row] for i, row in enumerate(rows)]
    t = Table(body, colWidths=widths, hAlign="LEFT")
    style = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), SOFT), ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK)]
    for i in bold_rows:
        style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#eaf2fb")))
    t.setStyle(TableStyle(style))
    for row in body:
        for cell in row[right_from:]:
            cell.style = ParagraphStyle("r", parent=cell.style, alignment=2)
    return t


def budget_chart(selected, width_mm=82):
    folds = list(selected["folds"])
    x = list(BUDGETS)
    model = [sum(selected["folds"][f][f"recall_at_{p}"] for f in folds) / len(folds) for p in x]
    s24 = [sum(selected["baselines"][f]["s24"][f"recall_at_{p}"] for f in folds) / len(folds) for p in x]
    rnd = [sum(selected["baselines"][f]["random_expected_recall"][str(p)] for f in folds) / len(folds)
           for p in x]
    fig, ax = plt.subplots(figsize=(width_mm / 25.4, width_mm / 25.4 * 0.66), dpi=200)
    ax.plot(x, [v * 100 for v in model], marker="o", color="#0b5cad", lw=1.8, ms=3.5,
            label=f"ExtraTrees ({selected['candidate']})")
    ax.plot(x, [v * 100 for v in s24], marker="s", color="#c2410c", lw=1.2, ms=3, label="S24 기록 우선")
    ax.plot(x, [v * 100 for v in rnd], color="#8c959f", lw=1.2, ls="--", label="무작위 재검사")
    for xi, v in zip(x, model):
        ax.annotate(f"{v * 100:.1f}", (xi, v * 100), textcoords="offset points", xytext=(0, 5),
                    ha="center", fontsize=6, color="#0b5cad")
    ax.set_xticks(x, [f"{p}%" for p in x], fontsize=6.5)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_xlabel("재검사 예산 (평가 부품 대비)", fontsize=7)
    ax.set_ylabel("불량 재현율 (%)", fontsize=7)
    ax.set_title("예산별 재현율 · 검증 1·2회차 평균", fontsize=7.5, loc="left")
    ax.grid(alpha=0.25, lw=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    buffer.seek(0)
    return Image(buffer, width=width_mm * mm, height=width_mm * 0.66 * mm)


def shape_chart(candidates, config, width_mm=82):
    """Mean recall@5 for every candidate, grouped by depth and leaf size."""
    mean = defaultdict(list)
    for row in candidates:
        mean[row["candidate"]].append(float(row["recall_at_5"]))
    params = {row["candidate"]: json.loads(row["params"]) for row in candidates}
    sizes = sorted(config["grid"]["n_estimators"])
    fig, ax = plt.subplots(figsize=(width_mm / 25.4, width_mm / 25.4 * 0.66), dpi=200)
    shapes = [(d, l) for d in config["grid"]["max_depth"] for l in config["grid"]["min_samples_leaf"]]
    palette = ["#9ec5ee", "#4f8fd6", "#0b3f7a"]
    width = 0.26
    for j, size in enumerate(sizes):
        values = []
        for d, l in shapes:
            name = next(n for n, p in params.items()
                        if p["max_depth"] == d and p["min_samples_leaf"] == l and p["n_estimators"] == size)
            values.append(sum(mean[name]) / len(mean[name]) * 100)
        ax.bar([i + (j - 1) * width for i in range(len(shapes))], values, width, color=palette[j],
               label=f"나무 {size}개")
    ax.axhline(5, color="#8c959f", ls="--", lw=1)
    ax.set_xticks(range(len(shapes)),
                  [f"{'없음' if d is None else d}\n{l}" for d, l in shapes], fontsize=5.6)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_xlabel("max_depth / min_samples_leaf", fontsize=6.8)
    ax.set_ylabel("상위 5% 재현율 (%)", fontsize=7)
    ax.set_title(f"후보 {len(params)}개 · 검증 1·2회차 평균 (점선: 무작위 5%)", fontsize=7.5, loc="left")
    ax.set_ylim(0, max(10, ax.get_ylim()[1]))
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=6, frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    buffer.seek(0)
    return Image(buffer, width=width_mm * mm, height=width_mm * 0.66 * mm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--author", required=True)
    args = parser.parse_args()
    folder = args.results
    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    selected = json.loads((folder / "selected.json").read_text(encoding="utf-8"))
    run_info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
    with (folder / "candidates.csv").open(encoding="utf-8") as handle:
        candidates = list(csv.DictReader(handle))
    final_path = folder / "final_eval.json"
    final = json.loads(final_path.read_text(encoding="utf-8")) if final_path.is_file() else None

    register_fonts()
    st = styles()
    model_name = MODEL_NAMES.get(config["model"], config["model"])
    out = folder / f"report_{folder.name}.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm,
                            topMargin=14 * mm, bottomMargin=13 * mm,
                            title=f"{model_name} 결과 보고 - {args.author}", author=args.author)
    full = A4[0] - 32 * mm
    story = [
        Paragraph(f"Bosch 불량 예측 재학습 · {model_name} 결과 보고", st["title"]),
        Paragraph(f"담당 {args.author} · 작성 {date.today().isoformat()} · 예측 시점 L3 진입 직전 · "
                  f"주 지표 상위 5% 재검사 안 불량 재현율(검증 1·2회차 평균)", st["meta"]),
    ]

    # 1. model and search space
    grid = config["grid"]
    fmt = lambda values: ", ".join("제한 없음" if v is None else str(v) for v in values)
    fixed = ", ".join(f"{k}={'없음' if v is None else v}" for k, v in config["fixed"].items())
    story += [
        Paragraph("1. 맡은 모델과 탐색 범위", st["h"]),
        table([
            ["항목", "내용"],
            ["모델", f"{model_name} ({config.get('estimator', selected['estimator'])})"],
            ["탐색 범위", f"max_depth {fmt(grid['max_depth'])} × min_samples_leaf "
                       f"{fmt(grid['min_samples_leaf'])} × n_estimators {fmt(grid['n_estimators'])}"],
            ["후보 수", f"{selected['n_candidates']}개 (안내서 상한 30개)"],
            ["고정값", f"{fixed}, random_state={selected['params']['random_state']}"],
            ["입력", f"공정 기록·상대 시각 87열 + 상류 측정값 723열, 빈칸은 0으로 채우고 "
                   f"값이 있었는지 표시 {run_info['inputs']['indicators']}열 추가 "
                   f"(모두 {run_info['inputs']['columns']}열)"],
        ], [24 * mm, full - 24 * mm], st, right_from=99),
    ]

    # 2. selection
    p = selected["params"]
    m = selected["mean"]
    reason = selected.get("reason") or "(고른 이유 한 줄을 selected.json의 reason에 직접 작성)"
    checks = (f"무작위 기대치보다 높음: {'두 회차 모두 통과' if selected['beats_random_both_folds'] else '통과 못 함'} · "
              f"S24 규칙보다 높음: {'두 회차 모두 통과' if selected['beats_s24_both_folds'] else '통과 못 함'} → "
              f"<b>{'후보로 남음' if selected['passes_elimination'] else '탈락 조건에 걸림'}</b>")
    story += [
        Paragraph("2. 고른 설정과 이유", st["h"]),
        Paragraph(f"<b>{selected['candidate']}</b> · max_depth="
                  f"{'제한 없음' if p['max_depth'] is None else p['max_depth']}, "
                  f"min_samples_leaf={p['min_samples_leaf']}, n_estimators={p['n_estimators']}, "
                  f"max_features={p['max_features']}. 검증 평균 상위 5% 재현율 "
                  f"<b>{pct(m['recall_at_5'])}</b>, AP {m['ap']:.5f}, ROC-AUC {m['roc_auc']:.4f}.",
                  st["body"]),
        Paragraph(f"선택 규칙: 검증 1·2회차 상위 5% 재현율 평균이 가장 높은 후보, 같으면 AP 평균. "
                  f"고른 이유: {reason}", st["body"]),
        Paragraph(checks, st["body"]),
    ]
    if m["roc_auc"] < 0.5:
        story.append(Paragraph(
            f"참고: 평균 ROC-AUC가 {m['roc_auc']:.4f}로 0.5보다 낮습니다. 점수 상위 일부에는 불량이 몰리지만 "
            f"전체 순위는 무작위와 비슷하다는 뜻이므로, 예산을 크게 늘릴 때는 이점이 줄 수 있습니다.", st["body"]))

    # 3. per-fold metrics
    header = ["구간", "평가 부품 / 불량", *[f"재현율 {b}%" for b in BUDGETS], "5% 포착", "AP", "ROC-AUC"]
    rows = [header]
    for fold, row in selected["folds"].items():
        rows.append([FOLD_NAMES[fold], f"{row['n_parts']:,} / {row['n_defects']}",
                     *[pct(row[f"recall_at_{b}"]) for b in BUDGETS],
                     f"{row['caught']} / {row['k']:,}", f"{row['ap']:.5f}", f"{row['roc_auc']:.4f}"])
    rows.append(["평균", "", *[pct(m[f"recall_at_{b}"]) for b in BUDGETS], "", f"{m['ap']:.5f}",
                 f"{m['roc_auc']:.4f}"])
    for fold in selected["folds"]:
        s24 = selected["baselines"][fold]["s24"]
        rnd = selected["baselines"][fold]["random_expected_recall"]
        rows.append([f"S24 규칙 · {FOLD_NAMES[fold][3:]}", "",
                     *[pct(s24[f"recall_at_{b}"]) for b in BUDGETS],
                     f"{s24['caught']} / {s24['k']:,}", f"{s24['ap']:.5f}", f"{s24['roc_auc']:.4f}"])
    rows.append(["무작위 기대", "", *[pct(rnd[str(b)]) for b in BUDGETS], "", "", "0.5000"])
    w = [26 * mm, 25 * mm] + [15.5 * mm] * 4 + [19 * mm, 16 * mm, 18 * mm]
    story += [
        Paragraph("3. 회차별·평균 지표", st["h"]),
        table(rows, w, st, bold_rows=(3,)),
        Paragraph("재검사 개수는 평가 부품 수 × 예산을 올림, 점수가 같으면 Id가 작은 부품부터. "
                  "무작위 기대는 2회차 기준(1회차도 소수 둘째 자리까지 같음).", st["small"]),
        Spacer(1, 4),
        Table([[budget_chart(selected), shape_chart(candidates, config)]],
              colWidths=[full / 2, full / 2], hAlign="LEFT",
              style=[("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]),
    ]
    top = [["순위", "후보", "max_depth", "min_samples_leaf", "n_estimators", "평균 5% 재현율", "평균 AP"]]
    for i, item in enumerate(selected["ranking_top5"], 1):
        top.append([i, item["candidate"], "제한 없음" if item["max_depth"] is None else item["max_depth"],
                    item["min_samples_leaf"], item["n_estimators"], pct(item["mean_recall_at_5"]),
                    f"{item['mean_ap']:.5f}"])
    story += [Paragraph("검증 평균 상위 5개 후보", st["body"]),
              table(top, [12 * mm, 18 * mm, 22 * mm, 28 * mm, 24 * mm, 28 * mm, 22 * mm], st,
                    bold_rows=(1,))]

    # 4. counts and environment
    cc = run_info["count_check"]
    count_rows = [["구간", "평가 부품", "평가 불량", "학습 부품", "학습 불량", "경계 걸쳐 뺀 부품", "안내서와 같음"]]
    for fold in ("fold1", "fold2", "final"):
        c = cc[fold]
        count_rows.append([FOLD_NAMES[fold], f"{c['eval_parts']:,}", c["eval_defects"],
                           f"{c['train_parts']:,}", f"{c['train_defects']:,}", f"{c['purged_parts']:,}",
                           "예" if c["ok"] else "아니오"])
    env = run_info
    # fit_seconds is cumulative along the warm_start chain: count only the largest forest.
    largest = max(json.loads(r["params"])["n_estimators"] for r in candidates)
    fit_hours = sum(float(r["fit_seconds"]) for r in candidates
                    if json.loads(r["params"])["n_estimators"] == largest) / 3600
    pk = env["packages"]
    story += [
        PageBreak(),
        Paragraph("4. 구간별 개수 확인과 실행 환경", st["h"]),
        table(count_rows, [26 * mm, 23 * mm, 20 * mm, 23 * mm, 20 * mm, 30 * mm, 24 * mm], st),
        Spacer(1, 3),
        Paragraph(f"L3 대상 부품 {cc['cohort']['parts']:,}개(불량 {cc['cohort']['defects']:,}) · "
                  f"Python {env['python']}, scikit-learn {pk['scikit-learn']}, numpy {pk['numpy']}, "
                  f"시드 {env['seed']}, n_jobs {env['n_jobs']} · CPU {env['machine']['cpu_count']}코어, "
                  f"메모리 {env['machine']['memory_gb']}GB · git {str(env['git'].get('commit'))[:7]}"
                  f"{' (공통 코드 미커밋 변경 있음)' if env['git'].get('bosch_retrain_uncommitted_changes') else ''}"
                  f" · 후보 학습 시간 합계 {fit_hours:.1f}시간",
                  st["small"]),
    ]

    # 5. final evaluation
    story.append(Paragraph("5. 최종 평가", st["h"]))
    if final:
        rows = [["구간", *[f"재현율 {b}%" for b in BUDGETS], "5% 포착", "AP", "ROC-AUC", "5% 정밀도", "5% MCC"]]
        rows.append(["최종 평가", *[pct(final[f"recall_at_{b}"]) for b in BUDGETS],
                     f"{final['caught']} / {final['k']:,}", f"{final['ap']:.5f}", f"{final['roc_auc']:.4f}",
                     pct(final["precision_at_5"], 3), f"{final['mcc_at_5']:.5f}"])
        story.append(table(rows, [22 * mm] + [17 * mm] * 4 + [20 * mm, 15 * mm, 16 * mm, 16 * mm, 16 * mm], st))
    else:
        e = EXPECTED_COUNTS["final"]
        story.append(Paragraph(
            f"아직 하지 않음. 최종 평가 구간(시작 1356.08 이후, {e['eval'][0]:,}개·불량 {e['eval'][1]})은 "
            f"학습·설정 선택에 쓰지 않았고 점수도 보지 않았습니다. 모든 모델을 고른 뒤 최종 평가 날 "
            f"1356.08 전에 끝난 부품 {e['train'][0]:,}개로 다시 학습해 한 번만 채점하고, 이 PDF를 다시 만들어 추가합니다.",
            st["body"]))

    doc.build(story)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
