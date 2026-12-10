"""Compare HistGB thresholds using the saved validation labels and scores only."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score


ROOT = Path(__file__).resolve().parent
COLUMNS = ('threshold', 'mcc', 'f1', 'precision', 'recall', 'tn', 'fp', 'fn', 'tp')


def threshold_metrics(labels, scores, thresholds):
    """Count all scores >= each threshold, including tied scores as one group."""
    order = np.argsort(scores, kind='stable')
    sorted_scores = scores[order]
    positives = np.r_[0, np.cumsum(labels[order], dtype=np.int64)]
    below = np.searchsorted(sorted_scores, thresholds, side='left')
    fn = positives[below]
    tn = below - fn
    tp = positives[-1] - fn
    fp = len(labels) - below - tp

    def divide(numerator, denominator):
        return np.divide(numerator, denominator, out=np.zeros(len(thresholds)), where=denominator > 0)

    denominator = np.sqrt((tp + fp).astype(float) * (tp + fn) * (tn + fp) * (tn + fn))
    return pd.DataFrame({
        'threshold': thresholds,
        'mcc': divide(tp * tn - fp * fn, denominator),
        'f1': divide(2 * tp, 2 * tp + fp + fn),
        'precision': divide(tp, tp + fp),
        'recall': divide(tp, tp + fn),
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
    }, columns=COLUMNS)


def verify(labels, scores, comparison, saved, selected, curves):
    optimum = curves['mcc'].max()
    if comparison.loc[selected, 'mcc'] != optimum:
        raise ValueError('The saved threshold does not reach the validation MCC maximum.')
    for key in COLUMNS[1:]:
        np.testing.assert_allclose(comparison.loc[selected, key], saved[key], rtol=1e-12, atol=1e-12)
    for threshold, point in comparison.iterrows():
        pred = scores >= threshold
        expected = [matthews_corrcoef(labels, pred), f1_score(labels, pred, zero_division=0),
                    precision_score(labels, pred, zero_division=0), recall_score(labels, pred, zero_division=0)]
        counts = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
        np.testing.assert_allclose(point[list(COLUMNS[1:])].to_numpy(), [*expected, *counts],
                                   rtol=1e-12, atol=1e-12)


def render(curves, comparison, selected, labels, path):
    plt.rcParams.update({'font.family': ['Malgun Gothic', 'DejaVu Sans'], 'axes.unicode_minus': False,
                         'font.size': 10, 'text.color': '#24364A', 'axes.labelcolor': '#24364A'})
    figure, axes = plt.subplots(2, 2, figsize=(13.3, 8.5), facecolor='#F4F8FA', layout='constrained')
    figure.get_layout_engine().set(rect=(.035, .085, .94, .785))
    figure.text(.05, .95, 'HistGB 판정 임계값에 따른 검증 성능', fontsize=23, weight='bold', va='center')
    figure.text(.05, .905, f'검증 제품 {len(labels):,}개  ·  실제 불량 {labels.sum():,}개  ·  점수 ≥ 임계값이면 불량으로 판정',
                fontsize=11, va='center')
    color = '#345C80'
    selected_color, reference_color = '#BC5127', '#536779'
    ticks = [0, .01, .05, .10, .20, .50, 1]

    for ax, key, title in zip(axes.flat, ('mcc', 'f1', 'precision', 'recall'),
                              ('MCC', 'F1', '정밀도 (Precision)', '재현율 (Recall)'), strict=True):
        percent = key in ('precision', 'recall')
        label_format = '.2%' if percent else '.4f'
        chosen, reference = (comparison.loc[value, key] for value in (selected, .5))
        ax.step(curves['threshold'], curves[key], where='pre', color=color, linewidth=1.45, zorder=2)
        for threshold, value, marker_color in [(selected, chosen, selected_color), (.5, reference, reference_color)]:
            ax.axvline(threshold, color=marker_color, linestyle='--', linewidth=1.2, zorder=3)
            ax.scatter(threshold, value, color=marker_color, edgecolor='white', linewidth=.9, s=48, zorder=4)
        ax.set_title(f'{title}  ·  선택 {chosen:{label_format}}  /  0.5 기준 {reference:{label_format}}',
                     loc='left', fontsize=12, weight='bold', pad=10)
        ax.set_xscale('symlog', linthresh=.01)
        ax.set_xlim(0, 1)
        ax.set_xticks(ticks, labels=['0', '0.01', '0.05', '0.10', '0.20', '0.50', '1.00'])
        ax.set_xlabel('불량 판정 임계값 (0.01 이상 로그 눈금)')
        if percent:
            ax.set_ylim(0, 1.035)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.set_ylim(min(0, curves[key].min()) - .008, curves[key].max() * 1.1)
        ax.set_axisbelow(True)
        ax.grid(color='#DBE5EC', linewidth=.75)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    handles = [Line2D([0], [0], color=selected_color, ls='--', marker='o', label=f'MCC 최대 임계값 {selected:.8f}'),
               Line2D([0], [0], color=reference_color, ls='--', marker='o', label='비교 임계값 0.5')]
    figure.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .025), ncols=2, frameon=False, fontsize=10)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'extended_results')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs')
    args = parser.parse_args()
    results = json.loads((args.source / 'results.json').read_text(encoding='utf-8'))
    with np.load(args.source / 'comparison_scores.npz', allow_pickle=False) as data:
        labels = data['validation_y']
        scores = data['validation_HistGB']
    expected = results['splits']['validation']
    assert len(labels) == expected['rows'] and int(labels.sum()) == expected['defects']
    assert np.all(np.isfinite(scores)) and np.all((0 <= scores) & (scores <= 1))
    saved = results['comparison']['HistGB']['validation']
    selected = saved['threshold']
    curves = threshold_metrics(labels, scores, np.unique(np.r_[0, scores, 1]))
    best_f1 = curves.loc[curves['f1'].idxmax(), 'threshold']
    examples = np.unique([.01, .05, .1, best_f1, selected, .3, .5])
    comparison = threshold_metrics(labels, scores, examples).set_index('threshold')
    verify(labels, scores, comparison, saved, selected, curves)

    args.output.mkdir(parents=True, exist_ok=True)
    render(curves, comparison, selected, labels, args.output / 'histgb-threshold.png')
    grid = np.unique(np.r_[np.linspace(0, 1, 1001), best_f1, selected])
    threshold_metrics(labels, scores, grid).to_csv(args.output / 'histgb-threshold-sweep.csv', index=False)
    print(comparison.to_string(float_format=lambda value: f'{value:.8f}'))


if __name__ == '__main__':
    main()
