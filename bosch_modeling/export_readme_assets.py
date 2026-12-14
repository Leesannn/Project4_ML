"""Export compact, GitHub-ready figures and metrics from the saved benchmark."""

import json
import shutil
import textwrap
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn

from compare_classic_models import WORKERS
from render_classic_comparison import LABELS


ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / 'results'
EXTENDED = ROOT / 'extended_results'
ASSETS = ROOT / 'docs'

KEYS = {
    'HistGB': ('max_iter', 'learning_rate', 'max_leaf_nodes', 'min_samples_leaf', 'l2_regularization'),
    'HistGB_balanced': ('max_iter', 'learning_rate', 'max_leaf_nodes', 'min_samples_leaf', 'l2_regularization'),
    'DecisionTree': ('criterion', 'max_depth', 'min_samples_leaf', 'splitter'),
    'RandomForest': ('n_estimators', 'max_depth', 'min_samples_leaf', 'max_features', 'bootstrap', 'max_samples'),
    'ExtraTrees': ('n_estimators', 'max_depth', 'min_samples_leaf', 'max_features', 'bootstrap'),
    'LogisticRegression': ('solver', 'C', 'l1_ratio', 'max_iter', 'tol'),
    'Linear_SGD': ('loss', 'penalty', 'alpha', 'max_iter', 'tol'),
    'Dummy': ('strategy',),
}


def load_settings(results):
    configs = {}
    for name in results['ranking']:
        candidate = results['comparison'][name]
        source = EXTENDED if candidate['group'] == 'new' else ORIGINAL
        artifact = joblib.load(source / 'candidate_models' / f'{name}.joblib')
        pipeline = artifact['model']
        classifier = pipeline.steps[-1][1] if hasattr(pipeline, 'steps') else pipeline
        assert type(classifier).__name__ == candidate['classifier']
        params = classifier.get_params(deep=False)
        if 'categorical_features' in params:
            params['categorical_features'] = params['categorical_features'].tolist()
        configs[name] = {
            'classifier': type(classifier).__name__,
            'estimator_params': params,
            'preprocessing_steps': [type(step).__name__ for _, step in pipeline.steps[:-1]]
            if hasattr(pipeline, 'steps') else [],
            'validation_selected_threshold': candidate['validation']['threshold'],
            'fit_warnings': artifact['warnings'],
        }
    return configs


def settings_figure(results, configs):
    plt.rcParams.update({'font.family': ['Malgun Gothic', 'DejaVu Sans'], 'axes.unicode_minus': False})
    fig, ax = plt.subplots(figsize=(15, 7.9), facecolor='#F4F8FA')
    ax.set_position((.038, .04, .924, .92))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    ink, muted, accent = '#21364A', '#496578', '#B34F2A'
    ax.text(0, .992, 'Bosch 불량 판별 모델 설정과 점수', va='top', fontsize=25, weight='bold', color=ink)
    ax.text(0, .915, '저장된 scikit-learn 모델의 실제 설정  /  검증 MCC 순서', va='top', fontsize=12, color=muted)
    model_x, params_x, weight_x, validation_x, final_x, ap_x = .017, .205, .673, .782, .876, .965
    ax.add_patch(plt.Rectangle((0, .797), 1, .071, color=ink, linewidth=0))
    for x, label, align in [
        (model_x, '모델', 'left'), (params_x, '주요 하이퍼파라미터', 'left'),
        (weight_x, '클래스 가중치', 'center'), (validation_x, '검증 MCC', 'center'),
        (final_x, '최종 MCC', 'center'), (ap_x, '최종 AP', 'center'),
    ]:
        ax.text(x, .833, label, fontsize=10, weight='bold', color='white', va='center', ha=align)

    row_height = .0845
    for i, name in enumerate(results['ranking']):
        record = results['comparison'][name]
        params = configs[name]['estimator_params']
        baseline = name == 'Dummy'
        chosen = name == results['winner']
        top = .797 - i * row_height
        y = top - row_height / 2
        face = '#FFF1EA' if chosen else 'white' if i % 2 == 0 else '#EAF1F6'
        ax.add_patch(plt.Rectangle((0, top - row_height), 1, row_height, color=face, linewidth=0))
        if chosen:
            ax.add_patch(plt.Rectangle((0, top - row_height), .004, row_height, color=accent, linewidth=0))
        title = LABELS[name] + (' *' if record['group'] == 'new' else '')
        ax.text(model_x, y, title, color=ink, fontsize=11, va='center', weight='bold' if chosen else 'normal')
        text = '   '.join(f'{key}={params[key]!r}' for key in KEYS[name])
        wrapped = textwrap.fill(text, width=64, break_long_words=False, break_on_hyphens=False)
        ax.text(params_x, y, wrapped, color=ink, fontsize=9, va='center', family='DejaVu Sans Mono', linespacing=1.45)
        class_weight = '—' if baseline else 'balanced' if params['class_weight'] == 'balanced' else 'None'
        ax.text(weight_x, y, class_weight, color=muted, fontsize=10, ha='center', va='center')
        for x, phase, key in [
            (validation_x, 'validation', 'mcc'), (final_x, 'holdout', 'mcc'), (ap_x, 'holdout', 'ap'),
        ]:
            ax.text(x, y, f'{record[phase][key]:.4f}', fontsize=11, ha='center', va='center',
                    weight='bold' if chosen and phase == 'validation' else 'normal',
                    color=accent if chosen and phase == 'validation' else ink)
    seeds = {config['estimator_params']['random_state'] for name, config in configs.items() if name != 'Dummy'}
    if len(seeds) != 1:
        raise ValueError('The non-baseline models no longer share a single random_state.')
    seed = seeds.pop()
    dummy_seed = configs['Dummy']['estimator_params']['random_state']
    workers = [f'{LABELS[name]}={config["estimator_params"]["n_jobs"]}' for name, config in configs.items()
               if config['estimator_params'].get('n_jobs') is not None]
    ax.text(0, .091, f'* 추가한 모델   |   random_state={seed} (Dummy는 {dummy_seed})   |   n_jobs: {", ".join(workers)}',
            va='center', fontsize=10, color=muted)
    ax.text(0, .057, 'HistGB 두 모델: log_loss, max_bins=255, early_stopping=False, 범주형 변수 20개',
            va='center', fontsize=10, color=muted)
    ax.text(0, .023, '최종 평가는 train에서 분리한 생산 구간입니다. 임계값은 검증에서 정한 값을 적용했습니다.',
            va='center', fontsize=10, color=muted)
    fig.savefig(ASSETS / 'model-parameters-and-scores.png', dpi=160)
    plt.close(fig)


def metrics_figure(results):
    """Show both splits at the thresholds listed in the table."""
    plt.rcParams.update({'font.family': ['Malgun Gothic', 'DejaVu Sans'], 'axes.unicode_minus': False})
    fig, ax = plt.subplots(figsize=(14, 10), facecolor='#F4F8FA')
    ax.set_position((.04, .037, .92, .925))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    ink, muted, accent = '#21364A', '#496578', '#B34F2A'
    ax.text(0, .986, 'Bosch 모델 8개의 검증·최종 평가 지표', va='top', fontsize=23, weight='bold', color=ink)
    ax.text(0, .937, '검증 MCC 순서  /  정밀도·재현율·F1은 표시된 임계값에서 계산', va='top', fontsize=11, color=muted)
    headers = ('모델', 'MCC', 'AP', 'ROC-AUC', '정밀도', '재현율', 'F1', '정확도', '판정 임계값')
    xs = (.014, .24, .334, .431, .528, .625, .719, .812, .926)
    keys = ('mcc', 'ap', 'roc_auc', 'precision', 'recall', 'f1', 'accuracy', 'threshold')
    row_height = .035
    for phase, heading, top in [('validation', '검증 구간', .89), ('holdout', '최종 평가 구간', .479)]:
        ax.text(0, top, f'{heading}  ·  {results["splits"][phase]["rows"]:,}개',
                fontsize=13, color=ink, weight='bold', va='top')
        header_top = top - .043
        ax.add_patch(plt.Rectangle((0, header_top - row_height), 1, row_height, color=ink, linewidth=0))
        for index, (position, label) in enumerate(zip(xs, headers, strict=True)):
            ax.text(position, header_top - row_height / 2, label, fontsize=10, weight='bold',
                    color='white', va='center', ha='left' if index == 0 else 'center')
        for index, name in enumerate(results['ranking']):
            source = results['comparison'][name][phase]
            row_top = header_top - (index + 1) * row_height
            y = row_top - row_height / 2
            picked = name == results['winner']
            background = '#FFF1EA' if picked else 'white' if index % 2 == 0 else '#EAF1F6'
            ax.add_patch(plt.Rectangle((0, row_top - row_height), 1, row_height, color=background, linewidth=0))
            ax.text(xs[0], y, LABELS[name], fontsize=10, color=ink, va='center',
                    weight='bold' if picked else 'normal')
            for x, key in zip(xs[1:], keys, strict=True):
                value = source[key]
                if key in ('precision', 'recall', 'accuracy'):
                    label = f'{value:.2%}'
                else:
                    label = f'{value:.8f}' if key == 'threshold' else f'{value:.4f}'
                highlight = picked and phase == 'validation' and key == 'mcc'
                ax.text(x, y, label, fontsize=9.5, color=accent if highlight else ink, va='center', ha='center',
                        weight='bold' if highlight else 'normal')
    ax.text(0, .083, '예측 점수가 임계값 이상이면 불량(1)으로 판정합니다. 최종 평가에도 검증에서 정한 임계값을 적용했습니다.',
            fontsize=10, color=muted, va='center')
    ax.text(0, .052, 'AP·ROC-AUC는 개별 임계값 대신 예측 점수의 순위를 사용합니다.', fontsize=10, color=muted, va='center')
    fig.savefig(ASSETS / 'evaluation-metrics.png', dpi=160)
    plt.close(fig)


def main():
    result = json.loads((EXTENDED / 'results.json').read_text(encoding='utf-8'))
    metadata = json.loads((ORIGINAL / 'metadata.json').read_text(encoding='utf-8'))
    assert result['sklearn_version'] == sklearn.__version__
    configs = load_settings(result)
    ASSETS.mkdir(exist_ok=True)
    settings = {
        'sklearn_version': sklearn.__version__,
        'threadpool_limit': WORKERS,
        'split': {
            'method': 'chronological by first observed production timestamp',
            'boundary_quantiles': [0.6, 0.8], 'quantile_method': 'higher',
            'timestamp_cutoffs': metadata['cutoffs'], 'rows': metadata['rows'],
            'excluded_rows': metadata['excluded_rows'], 'partitions': metadata['splits'],
        },
        'decision_rule': 'score >= validation_selected_threshold predicts Response=1',
        'threshold_selection': result['selection_rule'],
        'models': configs,
    }
    (ASSETS / 'model-parameters.json').write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding='utf-8')
    shutil.copyfile(EXTENDED / 'dashboard.png', ASSETS / 'model-comparison.png')
    shutil.copyfile(EXTENDED / 'model_comparison.csv', ASSETS / 'model-scores.csv')
    settings_figure(result, configs)
    metrics_figure(result)
    print(f'Exported settings, scores and three figures for {len(configs)} models.')


if __name__ == '__main__':
    main()
