"""README의 실험 흐름도와 전체 관계도를 PNG로 그린다.

실행: python docs/images/make_readme_diagrams.py
결과: docs/images/experiment_flow.png, docs/images/system_overview.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
for f in font_manager.findSystemFonts():
    if "Pretendard" in f:
        font_manager.fontManager.addfont(f)
names = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = "Pretendard" if "Pretendard" in names else "AppleGothic"

INK = "#1f2328"
MUTED = "#57606a"
LINE = "#8c959f"
GROUP_FILL = "#f6f8fa"
GROUP_EDGE = "#d0d7de"
ACCENT = "#257de0"
PLAN = "#f47230"


def box(ax, x, y, w, h, title, sub=None, edge=MUTED, fill="white", bold=True):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fill, ec=edge, lw=1.4, zorder=3))
    if sub:
        ax.text(x, y + 0.14, title, ha="center", va="center", fontsize=11.5, color=INK,
                fontweight="bold" if bold else "normal", zorder=4)
        ax.text(x, y - 0.17, sub, ha="center", va="center", fontsize=9.5, color=MUTED, zorder=4,
                linespacing=1.35)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=11.5, color=INK,
                fontweight="bold" if bold else "normal", zorder=4, linespacing=1.4)


def group(ax, x0, y0, x1, y1, title, color=MUTED):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=GROUP_FILL, ec=GROUP_EDGE, lw=1.2, zorder=1))
    ax.text(x0 + 0.15, y1 - 0.12, title, ha="left", va="top", fontsize=10.5, color=color,
            fontweight="bold", zorder=2)


def arrow(ax, pts, label=None, dashed=False, color=LINE, lpos=None, ha="center"):
    """pts: 꺾은선 좌표 목록. 마지막 구간에만 화살촉."""
    style = (0, (4, 3)) if dashed else "solid"
    c = PLAN if dashed else color
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=1.5, ls=style, zorder=2, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=13, color=c, lw=1.5,
                                 linestyle=style, zorder=2, shrinkA=0, shrinkB=0))
    if label:
        if lpos is None:
            a, b = pts[-2], pts[-1]
            lpos = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        ax.text(*lpos, label, ha=ha, va="center", fontsize=9.5, color=PLAN if dashed else MUTED, zorder=5,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def experiment_flow():
    fig, ax = canvas(14.4, 4.3)
    W, H = 2.3, 1.05
    y1, y2 = 3.55, 1.25
    row1 = [(1.5, "원본 CSV", "numeric + date"), (4.75, "시간순 분할", "Train 60 · Val 20 · Test 20"),
            (8.0, "1차 비교", "팀원 5명 × 모델 5종"), (11.25, "2차 세부 튜닝", "HistGB · 랜덤포레스트")]
    for x, t, s in row1:
        box(ax, x, y1, W, H, t, s)
    for (xa, *_), (xb, *_) in zip(row1, row1[1:]):
        arrow(ax, [(xa + W / 2, y1), (xb - W / 2, y1)], "상위 2종" if xa == 8.0 else None)
    box(ax, 1.5, y2, W, H, "L3 진입 전 실험", "L0~L2 열 723개", edge=ACCENT)
    box(ax, 6.4, y2, W + 0.3, H, "L3 중간 지점 실험", "L0~L3 앞부분 875열", edge=ACCENT)
    box(ax, 11.95, y2, W + 0.6, H, "릴리스 검증", "MLflow · Airflow · FastAPI", edge=ACCENT)
    # 2차 → L3 진입 전: 오른쪽 끝에서 내려와 왼쪽으로
    arrow(ax, [(11.25 + W / 2, y1), (13.9, y1), (13.9, 2.4), (1.5, 2.4), (1.5, y2 + H / 2)])
    arrow(ax, [(1.5 + W / 2, y2), (6.4 - (W + 0.3) / 2, y2)], "같은 설정")
    arrow(ax, [(6.4 + (W + 0.3) / 2, y2), (11.95 - (W + 0.6) / 2, y2)], "등록 예정", dashed=True)
    arrow(ax, [(1.5, y2 - H / 2), (1.5, 0.32), (11.95, 0.32), (11.95, y2 - H / 2)], "L3 진입 전 모델 등록",
          lpos=(6.4, 0.32))
    fig.savefig(OUT / "experiment_flow.png", dpi=170)
    plt.close(fig)


def system_overview():
    fig, ax = canvas(17.0, 10.6)
    W, H = 2.15, 0.9
    RW = 1.95

    # 그룹
    group(ax, 0.2, 8.55, 4.75, 10.4, "데이터")
    group(ax, 5.05, 8.55, 14.75, 10.4, "실험 · experiments → results")
    group(ax, 0.2, 0.35, 3.35, 8.1, "Airflow · pipelines/dags")
    group(ax, 3.65, 5.15, 13.4, 7.25, "MLflow Registry")
    group(ax, 4.4, 3.2, 14.4, 4.85, "FastAPI 예측 API · serving")
    group(ax, 7.3, 0.35, 16.8, 2.0, "모니터링 · deploy/k8s")

    # 1행: 데이터 → 실험
    r1 = 9.35
    row = [(1.3, "Kaggle 원본 CSV", "numeric · date"), (3.65, "시간순 분할", "Train · Val · Test"),
           (6.3, "1차 비교", "5명 × 모델 5종"), (8.75, "2차 세부 튜닝", "HistGB · 랜덤포레스트"),
           (11.2, "L3 진입 전", "HistGB #05 · NaN RF"), (13.65, "L3 중간 지점", "HistGB #05")]
    for x, t, s in row:
        box(ax, x, r1, RW, H, t, s, edge=ACCENT if x > 10 else MUTED)
    for (xa, *_), (xb, *_) in zip(row, row[1:]):
        lab = {6.3: "상위 2종", 11.2: "같은 설정"}.get(xa)
        arrow(ax, [(xa + RW / 2, r1), (xb - RW / 2, r1)], lab, lpos=((xa + xb) / 2, r1 + 0.62) if lab else None)

    # Airflow
    ax_x, AW = 1.77, 2.75
    dags = {"TD": (7.25, "bosch_training_data", "새 CSV 검사"),
            "TR": (6.15, "bosch_model_training", "재학습 · 검증 · 후보 등록"),
            "EV": (5.05, "bosch_model_evaluation", "champion·challenger 비교"),
            "FC": (2.95, "bosch_fastapi_check", "예측 API 상태 점검"),
            "DC": (1.15, "bosch_drift_check", "리플레이 후 드리프트 점검")}
    for _, (y, t, s) in dags.items():
        box(ax, ax_x, y, AW, H, t, s)
    arrow(ax, [(ax_x, 7.25 - H / 2), (ax_x, 6.15 + H / 2)])

    # MLflow
    R1x, R1y, R1w, R1h = 7.85, 6.05, 3.0, 1.25
    box(ax, R1x, R1y, R1w, R1h, "bosch-l3-risk", "champion v1 · HistGB #05\nchallenger v2 · NaN 랜덤포레스트",
        edge=ACCENT)
    box(ax, 5.02, R1y, 2.3, R1h, "학습·비교용 모델", "bosch-histgb-full-numeric\nbosch-f1-tuning")
    R2x = 11.85
    box(ax, R2x, 6.05, 2.4, H, "bosch-l3-mid-risk", "등록 예정", edge=PLAN)

    # FastAPI
    fy = 3.9
    RLx, PRx, MTx = 6.0, 8.7, 13.2
    box(ax, RLx, fy, W, 0.85, "POST /reload", "새 버전 다시 로드")
    box(ax, PRx, fy, W + 0.2, 0.85, "POST /predict", "PASS · RECHECK", edge=ACCENT)
    box(ax, MTx, fy, W, 0.85, "GET /metrics", "요청 수 · 응답 시간")

    # 모니터링
    my = 1.1
    RPx, EVx, PMx, GRx = 8.7, 10.95, 13.2, 15.5
    box(ax, RPx, my, W, H, "리플레이 Job", "Test 부품 재전송")
    box(ax, EVx, my, W, H, "Evidently", "드리프트 · 결측 점검")
    box(ax, PMx, my, W, H, "Prometheus", "ServiceMonitor 수집")
    box(ax, GRx, my, W, H, "Grafana", "통합 대시보드")

    # 연결
    arrow(ax, [(11.2 - 0.5, r1 - H / 2), (R1x + 0.6, R1y + R1h / 2)], "tools/mlflow 등록", lpos=(9.75, 7.85))
    arrow(ax, [(13.65, r1 - H / 2), (R2x + 0.3, 6.05 + H / 2)], "등록 예정", dashed=True, lpos=(12.75, 7.85))
    arrow(ax, [(ax_x + AW / 2, 6.15), (5.02 - 1.15, 6.15)])
    arrow(ax, [(ax_x + AW / 2, 5.05), (5.02 - 1.15, 5.6)])
    arrow(ax, [(R1x + 0.7, R1y - R1h / 2), (PRx - 0.2, fy + 0.425)], "@champion 로드", lpos=(8.6, 5.0))
    arrow(ax, [(R2x, 6.05 - H / 2), (PRx + 0.5, fy + 0.425)], "@champion 로드", dashed=True, lpos=(10.6, 5.0))
    arrow(ax, [(6.9, fy + 0.425), (6.9, R1y - R1h / 2)])
    ax.text(6.82, 5.0, "alias 변경 후", ha="right", va="center", fontsize=9.5, color=MUTED, zorder=5,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))
    arrow(ax, [(ax_x + AW / 2, 2.95), (PRx - 0.45, 2.95), (PRx - 0.45, fy - 0.425)], "상태 확인 요청",
          lpos=(5.6, 2.95))
    arrow(ax, [(ax_x + AW / 2, my), (RPx - W / 2, my)], "리플레이 실행", lpos=(5.3, my))
    arrow(ax, [(RPx + 0.3, my + H / 2), (RPx + 0.3, fy - 0.425)], "/predict 호출", lpos=(RPx + 0.3, 2.45))
    arrow(ax, [(RPx + W / 2, my), (EVx - W / 2, my)])
    arrow(ax, [(EVx + W / 2, my), (PMx - W / 2, my)])
    arrow(ax, [(PMx + W / 2, my), (GRx - W / 2, my)])
    arrow(ax, [(MTx, fy - 0.425), (PMx, my + H / 2)], "수집", lpos=(MTx, 2.45))

    # 범례
    ax.plot([14.95, 15.55], [10.05, 10.05], color=LINE, lw=1.5)
    ax.text(15.65, 10.05, "구현한 연결", va="center", fontsize=9.5, color=MUTED)
    ax.plot([14.95, 15.55], [9.65, 9.65], color=PLAN, lw=1.5, ls=(0, (4, 3)))
    ax.text(15.65, 9.65, "연결 예정", va="center", fontsize=9.5, color=MUTED)
    fig.savefig(OUT / "system_overview.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    experiment_flow()
    system_overview()
