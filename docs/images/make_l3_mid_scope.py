"""README의 'L3 중간 지점의 범위' 그림을 PNG로 그린다. 담당: 황유민.

모양(글꼴, 상자, 화살표)은 make_readme_diagrams.py 의 함수를 그대로 쓴다.
스테이션 범위는 bosch_analysis/checkpoints.py 의 l3_mid 정의,
열 수는 results/top_two/l3-mid-histgb-05-rf-03/schema/feature_columns.json 에서 센 값이다.

실행: python docs/images/make_l3_mid_scope.py
결과: docs/images/l3_mid_scope.png
"""
import matplotlib.pyplot as plt

from make_readme_diagrams import ACCENT, INK, MUTED, OUT, arrow, box, canvas, group

USED_EDGE, USED_FILL = "#1a7f37", "#dafbe1"      # 모델이 쓰는 기록
UNUSED_EDGE, UNUSED_FILL = "#8c959f", "#eaeef2"  # 쓰지 않는 기록


def l3_mid_scope():
    fig, ax = canvas(14.4, 4.5)
    W, H = 2.5, 1.05
    top, mid, bottom = 2.95, 2.12, 1.3

    group(ax, 0.2, 0.3, 7.55, 4.2, "모델이 쓰는 기록 · 875열", color=USED_EDGE)
    group(ax, 11.25, 0.3, 14.2, 4.2, "쓰지 않는 기록 · 93열")

    box(ax, 1.75, mid, W, H, "L0~L2 앞 공정", "측정값 723열", edge=USED_EDGE, fill=USED_FILL)
    box(ax, 5.85, top, W + 0.3, H, "S29~S32", "L3 앞부분 · 주 경로 · 126열", edge=USED_EDGE, fill=USED_FILL)
    box(ax, 5.85, bottom, W + 0.3, H, "S39~S41", "L3 앞부분 · 보조 경로 · 26열", edge=USED_EDGE, fill=USED_FILL)

    # 판정 시점: 두 경로를 함께 받는 세로로 긴 상자
    DX, DW, DH = 9.4, 2.7, 2.9
    box(ax, DX, mid, DW, DH, "", edge=ACCENT)
    ax.text(DX, mid + 0.62, "L3 중간 지점", ha="center", va="center", fontsize=12.5, color=INK,
            fontweight="bold", zorder=4)
    ax.text(DX, mid + 0.2, "여기서 판정", ha="center", va="center", fontsize=10.5, color=ACCENT,
            fontweight="bold", zorder=4)
    ax.text(DX, mid - 0.5, "S33~S37 또는 S43~S51에\n처음 도착한 시각", ha="center", va="center",
            fontsize=9.5, color=MUTED, zorder=4, linespacing=1.4)

    box(ax, 12.72, top, W - 0.2, H, "S33~S38", "L3 뒷부분 · 37열", edge=UNUSED_EDGE, fill=UNUSED_FILL)
    box(ax, 12.72, bottom, W - 0.2, H, "S43~S51", "L3 뒷부분 · 56열", edge=UNUSED_EDGE, fill=UNUSED_FILL)

    left = 5.85 - (W + 0.3) / 2
    arrow(ax, [(1.75 + W / 2, mid), (3.85, mid), (3.85, top), (left, top)])
    arrow(ax, [(3.85, mid), (3.85, bottom), (left, bottom)])
    for y in (top, bottom):
        arrow(ax, [(5.85 + (W + 0.3) / 2, y), (DX - DW / 2, y)])
        arrow(ax, [(DX + DW / 2, y), (12.72 - (W - 0.2) / 2, y)])

    fig.savefig(OUT / "l3_mid_scope.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    l3_mid_scope()
