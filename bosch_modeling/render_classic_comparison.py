"""Render and verify the expanded train-only benchmark without fitting models."""

import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from compare_classic_models import BASE, new_candidates
from train_validate import metrics, threshold_mcc


LABELS = {
    'Dummy': 'Dummy', 'Linear_SGD': 'Linear SGD', 'ExtraTrees': 'Extra Trees',
    'HistGB': 'HistGB', 'HistGB_balanced': 'HistGB (가중치)', 'DecisionTree': 'Decision Tree',
    'LogisticRegression': 'Logistic Regression', 'RandomForest': 'Random Forest',
}
NAVY = '#24364A'
BLUE = '#3F658A'
TEAL = '#007C76'
ORANGE = '#B64D24'
GRID = '#DDE7ED'


def verify(result, table, scores):
    for name, candidate in result['comparison'].items():
        val_y = scores['validation_y']
        val_probability = scores[f'validation_{name}']
        threshold = .5 if name == 'Dummy' else threshold_mcc(val_y, val_probability)[0]
        for phase in ('validation', 'holdout'):
            expected = candidate[phase]
            fresh = metrics(scores[f'{phase}_y'], scores[f'{phase}_{name}'], threshold)
            csv_row = table.loc[(table.model == name) & (table.split == phase)].iloc[0]
            for key, value in fresh.items():
                if not np.isclose(value, expected[key]) or not np.isclose(value, csv_row[key]):
                    raise ValueError(f'Metrics disagree in {name}, {phase}, {key}')


def render_chart(out, result, scores):
    order = result['ranking']
    comparison = result['comparison']
    winner = result['winner']
    plt.rcParams.update({'font.family': ['Malgun Gothic', 'DejaVu Sans'], 'font.size': 10,
                         'axes.unicode_minus': False, 'axes.labelcolor': NAVY, 'text.color': NAVY,
                         'xtick.color': NAVY, 'ytick.color': NAVY})
    fig = plt.figure(figsize=(15, 9.2), facecolor='#F4F8FA', layout='constrained')
    axes = fig.subplots(2, 2)
    fig.suptitle('Bosch 불량 판별 모델 8개 비교', x=.04, ha='left', fontsize=23, weight='bold')

    def style(ax):
        ax.set_facecolor('white')
        ax.set_axisbelow(True)
        ax.grid(axis='x', color=GRID, linewidth=.8)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)

    mcc_values = [comparison[name][phase]['mcc'] for name in order for phase in ('validation', 'holdout')]
    mcc_range = (min(mcc_values), max(mcc_values))

    def bar_panel(ax, phase, key, title, is_percent=False):
        style(ax)
        values = [comparison[name][phase][key] for name in order]
        colors = [ORANGE if name == winner else TEAL if comparison[name]['group'] == 'new' else BLUE for name in order]
        positions = np.arange(len(order))
        ax.barh(positions, values, color=colors, height=.64)
        ax.set_yticks(positions, [LABELS[name] + (' *' if comparison[name]['group'] == 'new' else '') for name in order])
        ax.invert_yaxis()
        minimum, maximum = mcc_range if key == 'mcc' else (min(values), max(values))
        scale = max(maximum, abs(minimum), .01)
        ax.set_xlim(minimum - scale * .28 if minimum < 0 else 0, max(0, maximum) + scale * .22)
        for i, value in enumerate(values):
            ax.annotate(f'{value:.1%}' if is_percent else f'{value:.3f}', (value, i),
                        xytext=(5 if value >= 0 else -5, 0), textcoords='offset points',
                        va='center', ha='left' if value >= 0 else 'right', fontsize=9)
        if is_percent:
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(title, loc='left', fontweight='bold', pad=10)

    bar_panel(axes[0, 0], 'validation', 'mcc', '검증 MCC  ·  모델 선택 기준')
    bar_panel(axes[0, 1], 'holdout', 'mcc', '최종 평가 MCC  ·  검증에서 정한 임계값 적용')
    bar_panel(axes[1, 0], 'holdout', 'recall', '최종 평가 재현율  ·  불량 중 탐지한 비율', is_percent=True)

    ax = axes[1, 1]
    style(ax)
    ax.grid(axis='y', color=GRID, linewidth=.8)
    y = scores['holdout_y']
    colors = {'DecisionTree': '#007C76', 'LogisticRegression': '#6D53A3', 'RandomForest': '#2B609C'}
    lines = list(dict.fromkeys([winner, 'DecisionTree', 'LogisticRegression', 'RandomForest', 'HistGB']))
    for name in lines:
        precision, recall, _ = precision_recall_curve(y, scores[f'holdout_{name}'])
        ap = comparison[name]['holdout']['ap']
        color = ORANGE if name == winner else colors.get(name, BLUE)
        ax.step(recall, precision, where='post', color=color, linewidth=1.6 if name == winner else 1.15,
                label=f'{LABELS[name]}  ({ap:.3f})')
    ax.axhline(y.mean(), color='#617384', linestyle='--', linewidth=.9, label=f'무작위 기준 ({y.mean():.3f})')
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='재현율', ylabel='정밀도')
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title('최종 평가 정밀도–재현율 곡선  ·  괄호는 AP', loc='left', fontweight='bold', pad=10)
    ax.legend(loc='upper right', frameon=False, fontsize=8.5)
    fig.get_layout_engine().set(rect=(.018, .055, .97, .93))
    fig.text(.04, .019, f'* 추가 모델   |   주황색은 검증 MCC 1위   |   최종 평가 {len(y):,}개, 불량 {y.sum():,}개', fontsize=9)
    fig.savefig(out / 'dashboard.png', dpi=160)
    plt.close(fig)


def render_report(out, result):
    comparison = result['comparison']
    ranking = result['ranking']
    winner = result['winner']
    best = comparison[winner]
    final = best['holdout']
    headings = ['모델', '검증 MCC', '검증 AP', '최종 MCC', '최종 AP', '최종 정밀도',
                '최종 재현율', '불량 탐지', '불량 미탐', '정상 오탐', '임계값']
    table_rows = []
    for name in ranking:
        val = comparison[name]['validation']
        held = comparison[name]['holdout']
        title = LABELS[name] + (' *' if comparison[name]['group'] == 'new' else '')
        values = [title, f'{val["mcc"]:.4f}', f'{val["ap"]:.4f}', f'{held["mcc"]:.4f}', f'{held["ap"]:.4f}',
                  f'{held["precision"]:.2%}', f'{held["recall"]:.2%}', f'{held["tp"]:,}', f'{held["fn"]:,}',
                  f'{held["fp"]:,}', f'{val["threshold"]:.6g}']
        row_class = ' class="winner"' if name == winner else ''
        table_rows.append(f'<tr{row_class}><th scope="row">{html.escape(title)}</th>' + ''.join(
            f'<td>{value}</td>' for value in values[1:]) + '</tr>')
    header = ''.join(f'<th scope="col">{value}</th>' for value in headings)
    options = {
        'DecisionTree': ('criterion', 'max_depth', 'min_samples_leaf', 'class_weight'),
        'LogisticRegression': ('solver', 'C', 'max_iter', 'tol', 'class_weight'),
        'RandomForest': ('n_estimators', 'max_depth', 'min_samples_leaf', 'max_features',
                         'bootstrap', 'max_samples', 'class_weight'),
    }
    parameters = []
    for name, pipe in new_candidates().items():
        config = pipe.steps[-1][1].get_params()
        pairs = ', '.join(f'{key}={config[key]!r}' for key in options[name])
        notes = comparison[name]['warnings']
        extra = f'<br>학습 경고: {html.escape(" / ".join(notes))}' if notes else ''
        parameters.append(f'<li><b>{LABELS[name]}</b> <code>{html.escape(pairs)}</code>{extra}</li>')
    report = f'''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bosch 불량 판별 모델 비교</title><style>
body {{margin:0;background:#f4f8fa;color:#24364a;font:16px/1.6 "Malgun Gothic",sans-serif}}
main {{max-width:1260px;margin:auto;padding:40px 24px}} h1 {{font-size:36px;line-height:1.2;margin:0 0 12px}}
h2 {{font-size:22px;margin:36px 0 12px}} p {{max-width:850px}} figure {{margin:24px 0}}
img {{display:block;width:100%;height:auto;border:1px solid #dbe5ec;border-radius:12px}}
.table-scroll {{overflow-x:auto;border:1px solid #dbe5ec;border-radius:12px;background:white}}
table {{width:100%;min-width:940px;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}
th,td {{text-align:right;padding:12px 10px;border-bottom:1px solid #e1e9ee;white-space:nowrap}}
thead {{background:#24364a;color:white}} th:first-child {{text-align:left}}
.winner {{background:#fff2eb;font-weight:700}} code {{font-size:14px;overflow-wrap:anywhere}} a {{color:#15636a}}
</style></head><body><main>
<h1>Bosch 불량 판별 모델 8개 비교</h1>
<p>검증 MCC가 가장 높은 모델은 <strong>{LABELS[winner]}</strong>입니다. 검증 MCC <strong>{best['validation']['mcc']:.4f}</strong>, 최종 평가 MCC <strong>{final['mcc']:.4f}</strong>를 기록했습니다.</p>
<p>검증에서 정한 임계값으로 최종 평가 불량 {final['tp']+final['fn']:,}개 중 <strong>{final['tp']:,}개</strong>를 탐지했고, 정상 {final['fp']:,}개를 불량으로 판정했습니다.</p>
<figure><img src="dashboard.png" width="2400" height="1472" alt="검증 및 최종 평가 MCC, 최종 재현율, 최종 정밀도–재현율 곡선"></figure>
<h2>같은 데이터로 평가한 모델별 결과</h2>
<div class="table-scroll"><table><thead><tr>{header}</tr></thead><tbody>{''.join(table_rows)}</tbody></table></div>
<p>별표(*)는 이번에 추가한 모델입니다. AP는 정밀도–재현율 곡선을 요약하는 지표입니다. 정밀도는 불량으로 표시한 제품 중 실제 불량의 비율이고, 재현율은 전체 실제 불량 중 탐지한 비율입니다.</p>
<h2>비교 방법</h2>
<p>처음 비교에서 만든 train 특징과 시간 분할을 그대로 사용했습니다. 학습 {result['splits']['train']['rows']:,}건, 검증 {result['splits']['validation']['rows']:,}건, 최종 평가 {result['splits']['holdout']['rows']:,}건입니다. 생산 구간이 경계를 넘거나 시각이 확인되지 않은 {result['excluded_rows']:,}건은 기존 분할에서 제외됐습니다.</p>
<p>신규 모델 3개는 동일한 학습 행과 {result['shared_features']}개 공통 변수를 사용했습니다. 기존 부스팅 모델의 내부 필터를 거친 변수는 {result['boosting_features']}개입니다. 기존 모델 5개를 다시 불러 검증 결과가 재현되는지 확인했습니다. 세 대회 test 파일을 사용하지 않았습니다.</p>
<p>각 모델의 판정 임계값은 검증 MCC로 고정했습니다. Dummy는 0.5를 사용했습니다. 최종 평가는 처음 보고한 시간 구간과 같습니다. 표의 최종 수치는 모델 간 비교를 위한 재평가이며 모델 선택은 검증 MCC를 따릅니다. 새 독립 평가 구간과 교차 검증 결과는 포함하지 않습니다.</p>
<h2>추가 모델의 학습 설정</h2>
<ul>{''.join(parameters)}</ul>
<p>신규 모델은 모두 클래스 균형 가중치와 시드 42를 사용했습니다. 두 트리 모델은 Extra Trees와 같은 결측 대체 방식(-999 및 결측 표시)을 사용했습니다. 로지스틱 회귀는 Linear SGD와 같이 결측을 0으로 대체하고 결측 표시를 추가한 뒤 표준화했습니다. Random Forest는 각 트리의 부트스트랩 표본을 학습 행 수의 50% 크기로 뽑았으며, 학습 구간 전체를 표본 추출 대상으로 사용했습니다.</p>
<p><a href="model_comparison.csv">전체 지표 CSV</a> · <a href="results.json">검증·최종 평가 상세 JSON</a> · <a href="best_model.joblib">선택 모델</a></p>
</main></body></html>'''
    (out / 'report.html').write_text(report, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE / 'extended_results')
    out = parser.parse_args().output
    result = json.loads((out / 'results.json').read_text(encoding='utf-8'))
    table = pd.read_csv(out / 'model_comparison.csv', float_precision='round_trip')
    with np.load(out / 'comparison_scores.npz', allow_pickle=False) as scores:
        verify(result, table, scores)
        render_chart(out, result, scores)
    render_report(out, result)
    print('Verified both splits for all eight models and saved dashboard and report.')
