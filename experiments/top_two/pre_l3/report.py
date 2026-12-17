import argparse
from collections import Counter
from fractions import Fraction
import itertools
import json
from pathlib import Path

import pymupdf as pdf


REPO = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser(description='Generate the pre-L3 tuning PDF from saved results.')
parser.add_argument('--results-dir', type=Path,
                    default=REPO / 'results' / 'top_two' / 'pre-l3-histgb-05-rf-03')
parser.add_argument('--output', type=Path, default=REPO / 'data' / 'pre_l3' / 'L3_진입전_불량예측_F1_튜닝.pdf')
args = parser.parse_args()
W, H = 595, 842
LEFT, RIGHT = 42, 553
INK = (0.07, 0.16, 0.24)
BODY = (0.15, 0.24, 0.33)
MUTED = (0.30, 0.38, 0.45)
ACCENT = (0.02, 0.34, 0.43)
PALE = (0.89, 0.95, 0.96)
ROW = (0.96, 0.98, 0.99)
LINE = (0.80, 0.87, 0.90)
WHITE = (1, 1, 1)
FONT_PATH = {'r': 'C:/Windows/Fonts/malgun.ttf', 'b': 'C:/Windows/Fonts/malgunbd.ttf'}
FONTS = {key: pdf.Font(fontfile=value) for key, value in FONT_PATH.items()}
document = pdf.open()
document.set_metadata({'title': 'L3 진입 전 불량 예측 모델 튜닝',
                       'subject': 'L0-L2 기반 히스토그램 그래디언트 부스팅 및 랜덤포레스트'})


def read(name):
    return json.loads((args.results_dir / f'{name}.json').read_text(encoding='utf-8'))


def box(page, x0, y0, x1, y1, color):
    page.draw_rect(pdf.Rect(x0, y0, x1, y1), color=None, fill=color)


def text(page, x, y, content, size=10, font='r', color=BODY, end=False):
    content = str(content)
    width = FONTS[font].text_length(content, fontsize=size)
    if end:
        x -= width
    assert LEFT - 0.1 <= x and x + width <= RIGHT + 0.1 and 20 <= y < 825, (x, y, content, width)
    page.insert_text((x, y), content, fontname=font, fontsize=size, color=color)


def para(page, y, content, size=10, color=BODY):
    words = content.split()
    line = ''
    for word in words:
        next_line = f'{line} {word}' if line else word
        if line and FONTS['r'].text_length(next_line, fontsize=size) > RIGHT - LEFT:
            text(page, LEFT, y, line, size, color=color)
            y += size * 1.6
            line = word
        else:
            line = next_line
    if line:
        text(page, LEFT, y, line, size, color=color)
        y += size * 1.6
    return y


def new_page(section, title, subtitle):
    page = document.new_page(width=W, height=H)
    for key, path in FONT_PATH.items():
        page.insert_font(fontname=key, fontfile=path)
    box(page, LEFT, 38, LEFT + 30, 42, ACCENT)
    text(page, LEFT, 59, section, 9, 'b', ACCENT)
    text(page, LEFT, 94, title, 23, 'b', INK)
    text(page, LEFT, 117, subtitle, 9.5, color=MUTED)
    return page


def heading(page, y, label):
    text(page, LEFT, y, label, 14, 'b', INK)


def table(page, top, headers, rows, widths, numeric=(), row_height=26, first=(), size=9):
    assert sum(widths) == RIGHT - LEFT
    edges = list(itertools.accumulate(widths, initial=LEFT))
    for i, row in enumerate([headers, *rows]):
        box(page, LEFT, top, RIGHT, top + row_height,
            INK if i == 0 else PALE if i - 1 in first else ROW if i % 2 else WHITE)
        for col, value in enumerate(row):
            right = col in numeric
            x = edges[col + 1] - 6 if right else edges[col] + 6
            bold = 'b' if i == 0 or i - 1 in first else 'r'
            value_width = FONTS[bold].text_length(str(value), fontsize=size)
            assert value_width <= widths[col] - 10, (i, col, value, value_width)
            text(page, x, top + row_height * 0.65, value, size,
                 bold, WHITE if i == 0 else ACCENT if i - 1 in first else BODY, end=right)
        top += row_height
    page.draw_line((LEFT, top), (RIGHT, top), color=LINE, width=0.6)
    return top


def decimal(value):
    return '계산 불가' if value is None else f'{value:.4f}'


def percent(value, digits=2):
    return '계산 불가' if value is None else f'{value:.{digits}%}'


def metric_row(metrics):
    return (decimal(metrics['f1']), percent(metrics['recall']), percent(metrics['precision']),
            percent(metrics['fpr'], 4))


def confusion(metrics):
    return tuple(f"{metrics[key]:,}" for key in ('tp', 'fn', 'fp', 'tn'))


def exact(metrics):
    tp, fn, fp = (metrics[key] for key in ('tp', 'fn', 'fp'))
    return Fraction(2 * tp, 2 * tp + fp + fn), Fraction(tp, tp + fn)


def check_metrics(metrics, summary):
    assert metrics['tp'] + metrics['fn'] == summary['positive']
    assert metrics['fp'] + metrics['tn'] == summary['count'] - summary['positive']
    f1, recall = exact(metrics)
    assert float(f1) == metrics['f1'] and float(recall) == metrics['recall']
    predicted = metrics['tp'] + metrics['fp']
    assert metrics['precision'] == (metrics['tp'] / predicted if predicted else 0.0)
    assert metrics['fpr'] == metrics['fp'] / (summary['count'] - summary['positive'])


def verify_order(ranked):
    pairs = [exact(item['validation']) for item in ranked]
    assert pairs == sorted(pairs, reverse=True)
    for position, (pair, item) in enumerate(zip(pairs, ranked), start=1):
        assert item['rank'] == pairs.index(pair) + 1 and item['rank'] <= position


def rank_label(rank, counts):
    return f'{rank}=' if counts[rank] > 1 else str(rank)


split = read('split')
results = read('results')
locked = read('validation_locked')
families = results['families']
combined = results['combined']
assert locked['combined'] == combined
assert len(families) == 2 and results['threshold'] == 0.5
assert sum(part['count'] for part in split['splits'].values()) == split['valid_time_rows']
verify_order(combined)
for family, prior in zip(families, locked['families']):
    assert len(family['attempts']) == 10 and family['state'] == 'complete'
    assert len({json.dumps(item['params'], sort_keys=True) for item in family['attempts']}) == 10
    assert family['ranking'] == prior['ranking']
    verify_order(family['ranking'])
    valid = [item for item in family['attempts'] if 'validation' in item]
    anchor = max((item for item in valid if item['id'] <= 6),
                 key=lambda item: (*exact(item['validation']), -item['id']))
    assert family['refinement']['anchor'] == anchor['id']
    for item in valid:
        check_metrics(item['validation'], split['splits']['Validation'])
    if family['ranking']:
        winner = family['ranking'][0]
        assert winner['id'] == max(valid, key=lambda item: (*exact(item['validation']), -item['id']))['id']
        assert winner['full_params']['random_state'] is None
        check_metrics(family['test'], split['splits']['Test'])

short = {'hist': '히스토그램 부스팅', 'forest': '랜덤포레스트'}
page = new_page('제조데이터 불량 분류', 'L3 진입 전 불량 예측 모델 튜닝',
                'L0-L2 수치 특성  |  시간순 60 / 20 / 20  |  불량 판정 임계값 0.5')
heading(page, 152, '모델별 기준 조합과 최고 조합')
summary_rows = []
for family in families:
    base = family['attempts'][0].get('validation', {})
    best = family['ranking'][0] if family['ranking'] else None
    summary_rows.append((short[family['key']], decimal(base.get('f1')),
                         f"#{best['id']:02}" if best else '-', decimal(best['validation']['f1']) if best else '-',
                         decimal(family.get('test', {}).get('f1'))))
y = table(page, 166, ('모델', '기준 Val F1', '최고 조합', '최고 Val F1', '최종 Test F1'),
          summary_rows, (155, 90, 70, 98, 98), numeric=(1, 2, 3, 4), row_height=27, first=(0, 1))
y = para(page, y + 26,
         '기준 F1은 앞선 전체 공정 튜닝의 모델별 최적 설정을 L3 진입 전 데이터로 다시 학습한 값입니다. '
         '기준 조합 1개와 주변 탐색 후보 9개를 모델별로 비교했습니다.')
if all(family.get('test') and family['test']['tp'] + family['test']['fp'] == 0 for family in families):
    test_positive = split['splits']['Test']['positive']
    y = para(page, y + 5, f'최종 Test에서 두 모델 모두 전체 제품을 정상으로 판정했습니다. '
             f'실제 불량 {test_positive:,}건을 모두 놓쳤습니다.', size=9.5, color=ACCENT)
heading(page, y + 16, '시간순 데이터 분할')
rows = []
for name, unit in split['splits'].items():
    rows.append((name, f"{unit['count']:,}", f"{unit['positive']:,}",
                 percent(unit['positive'] / unit['count'], 4), f"{unit['first']:g} ~ {unit['last']:g}"))
y = table(page, y + 29, ('구간', '전체 건수', '불량 건수', '불량 비율', 'L3 첫 관측 시각'),
          rows, (100, 101, 90, 95, 125), numeric=(1, 2, 3, 4), row_height=27)
y = para(page, y + 26,
         f"train_numeric.csv와 train_date.csv를 Id로 연결했습니다. L3 시각 기록이 없는 "
         f"{split['missing_time_rows']:,}건(불량 {split['missing_time_positive']:,}건)을 제외했습니다. "
         f"학습 입력은 L0-L2 수치 특성 {split['feature_count']}개입니다.")
y = para(page, y + 5, '제품별 L3 날짜값 중 가장 이른 값을 진입 시각의 대용으로 썼습니다. '
         '이 값과 Id로 오름차순 정렬했습니다. 시간 범위는 원본 수치 단위입니다.')
heading(page, y + 15, '탐색과 순위 기준')
y = para(page, y + 39, '앞선 세부 튜닝의 부스팅 #10과 랜덤포레스트 #09를 출발점으로 삼았습니다. 모델마다 출발점과 '
         '초기 변형 5개를 먼저 평가하고, 그중 가장 높은 조합 주변에서 미실행 설정 4개를 추가했습니다.')
y = para(page, y + 5, 'F1, 재현율 순으로 반올림 전 값을 비교했습니다. 둘 다 같으면 순위표에서는 공동 순위, '
         '모델별 대표 설정은 먼저 실행한 조합을 적용했습니다. 난수 시드는 지정하지 않았습니다.')
y = para(page, y + 5, '두 모델의 선택을 확정한 뒤에만 이번 Test 점수를 계산했습니다. 원본 데이터는 앞선 실험과 '
         '공유하며, 이번 분할은 L3 첫 관측 시각을 기준으로 새로 만들었습니다.')
para(page, y + 5, f"실행 환경 scikit-learn {results['sklearn']}. F1은 0~1, 나머지 지표는 백분율입니다.",
     size=9, color=MUTED)

for family in families:
    hist = family['key'] == 'hist'
    selected = family['ranking'][0]['id'] if family['ranking'] else None
    attempts = family['attempts']
    done = sum('validation' in item for item in attempts)
    page = new_page('모델별 Validation 순위', family['model'],
                    f"시도 {len(attempts)}건 · 성공 {done}건 · 실패 {len(attempts) - done}건"
                    f"  |  주변 탐색 기준 #{family['refinement']['anchor']:02}")
    metrics_headers = ('Val F1', '재현율', '정밀도', '오탐률')
    if hist:
        headers = ('순위', '조합', '단계', '가중치', '학습률', '잎 수', '잎 최소', 'L2', '반복 상한', *metrics_headers)
        widths = (31, 34, 33, 35, 35, 32, 38, 27, 46, 47, 49, 51, 53)
    else:
        headers = ('순위', '조합', '단계', '가중치', '깊이', '잎 최소', '특성 수', '트리 수', *metrics_headers)
        widths = (33, 36, 36, 41, 42, 43, 43, 43, 47, 47, 47, 53)
    assert sum(widths) == RIGHT - LEFT
    rows = []
    counts = Counter(item['rank'] for item in family['ranking'])
    for item in family['ranking']:
        params = item['params']
        settings = ((params['learning_rate'], params['max_leaf_nodes'], params['min_samples_leaf'],
                     params['l2_regularization'], params['max_iter']) if hist else
                    (params['max_depth'], params['min_samples_leaf'], params['max_features'], params['n_estimators']))
        rows.append((rank_label(item['rank'], counts), f"#{item['id']:02}", item['phase'],
                     params['class_weight']['1'], *settings, *metric_row(item['validation'])))
    y = table(page, 146, headers, rows, widths, numeric=tuple(range(3, len(headers))),
              row_height=27, first=(0,) if rows else (), size=8.2)
    y = para(page, y + 23, '가중치는 불량 클래스의 값이며 정상 클래스는 1입니다. '
             '조합 #01은 기존 최고 설정을 다시 학습한 기준 조합입니다.', size=9, color=MUTED)
    if hist:
        y = para(page, y + 4, '반복 상한은 max_iter입니다. 조기 종료는 기본 auto 설정으로 Train 내부에서 '
                 '결정했습니다. 결측값은 내장 결측 처리에 맡겼습니다.', size=9, color=MUTED)
        if selected is not None:
            item = family['ranking'][0]
            y = para(page, y + 4, f"선택 조합 #{selected:02}의 실제 학습 반복 수는 {item['fitted_iterations']}회입니다.",
                     size=9, color=MUTED)
    else:
        y = para(page, y + 4, '특성 수는 max_features입니다. sqrt는 특성 수의 제곱근을 뜻합니다. '
                 '결측값은 각 열의 Train 최솟값에서 1을 뺀 값으로 채웠습니다.', size=9, color=MUTED)
    selected_rows = family['ranking'][:3]
    if selected_rows:
        heading(page, y + 16, '상위 조합의 Validation 혼동행렬')
        y = table(page, y + 30, ('조합', 'TP', 'FN', 'FP', 'TN'),
                  [(f"#{item['id']:02}", *confusion(item['validation'])) for item in selected_rows],
                  (95, 104, 104, 104, 104), numeric=(1, 2, 3, 4), row_height=23)
    for attempt in attempts:
        if 'error' in attempt:
            y = para(page, y + 21, f"조합 #{attempt['id']:02} 실패. {attempt['error']} "
                     f"설정 {json.dumps(attempt['params'], ensure_ascii=False)}", size=8.4, color=MUTED)

page = new_page('두 모델 통합', '전체 후보 Validation 순위',
                '정확한 불량 F1 내림차순  |  동률이면 불량 재현율 우선')
counts = Counter(item['rank'] for item in combined)
rows = [(rank_label(item['rank'], counts), short[item['key']], f"#{item['id']:02}", item['model_rank'],
         *metric_row(item['validation'])) for item in combined]
y = table(page, 145, ('통합 순위', '모델', '조합', '모델 내', 'F1', '재현율', '정밀도', '오탐률'),
          rows, (57, 118, 42, 51, 53, 56, 60, 74), numeric=(3, 4, 5, 6, 7),
          row_height=26, size=9, first=(0, 1, 2))
y = para(page, y + 25,
         '조합 번호와 하이퍼파라미터는 앞의 모델별 표에서 확인할 수 있습니다. '
         '정밀도와 오탐률은 불량 판정의 정확성과 정상 제품 재검사 부담을 보여줍니다.', size=9, color=MUTED)

for family in families:
    if not family['ranking']:
        continue
    selected = family['ranking'][0]
    validation = selected['validation']
    test = family['test']
    page = new_page('모델별 1위의 Test 평가', family['model'],
                    f"{family['estimator']}  |  Validation 최적 조합 #{selected['id']:02}")
    box(page, LEFT, 145, RIGHT, 220, PALE)
    text(page, LEFT + 15, 168, 'Validation 불량 F1', 10, 'b', ACCENT)
    text(page, LEFT + 15, 200, decimal(validation['f1']), 25, 'b', INK)
    text(page, LEFT + 262, 168, '최종 Test 불량 F1', 10, 'b', ACCENT)
    text(page, LEFT + 262, 200, decimal(test['f1']), 25, 'b', INK)
    heading(page, 250, 'Validation 및 Test 지표')
    y = table(page, 263, ('구간', '불량 F1', '재현율', '정밀도', '오탐률', 'TP', 'FN', 'FP', 'TN'),
              [(name, *metric_row(score), *confusion(score))
               for name, score in (('Validation', validation), ('Test', test))],
              (66, 59, 55, 57, 65, 40, 46, 54, 69), numeric=tuple(range(1, 9)), first=(1,))
    y = para(page, y + 24, f"Test 불량 {test['tp'] + test['fn']:,}건 중 {test['tp']:,}건을 검출했고 "
             f"{test['fn']:,}건을 놓쳤습니다. 정상 {test['fp']:,}건을 불량으로 잘못 판정했습니다.")
    heading(page, y + 18, '실제 사용한 하이퍼파라미터')
    settings = sorted(selected['full_params'].items())
    half = (len(settings) + 1) // 2
    y += 36
    for index in range(half):
        for column, (name, value) in enumerate(settings[index:index + 1] + settings[index + half:index + half + 1]):
            x = LEFT + 257 * column
            if index % 2 == 0:
                box(page, x, y - 13, x + 254, y + 4, ROW)
            tag = str(value) if not isinstance(value, dict) else '{0: 1, 1: ' + str(value['1']) + '}'
            text(page, x + 6, y, name, 8.6, 'b')
            text(page, x + 248, y, tag, 8.6, end=True)
        y += 20
    heading(page, y + 8, '전처리와 판정')
    processing = ('수치 결측값을 그대로 두고 모델의 내장 결측 처리를 사용했습니다.'
                  if family['key'] == 'hist' else
                  '수치 결측값은 Train의 각 열 최솟값보다 1 낮은 값으로 대체했습니다.')
    para(page, y + 31, processing + ' 스케일링 없이 불량 확률 0.5 이상을 불량으로 판정했습니다.')

page = new_page('데이터 처리', 'L3 진입 전 입력 구성',
                '원본 시간값 기준  |  L0-L2의 관측 가능 범위')
heading(page, 154, '제품별 시점과 입력')
y = para(page, 180, '제품별로 L3 날짜 열의 첫 관측값을 진입 시각의 대용으로 사용했습니다. 원본의 스테이션 시간은 '
         '센서별 관측 가능 시각을 완전히 확인할 수 없으므로, L0-L2 스테이션의 마지막 유효 시각이 '
         'L3 첫 관측보다 이른 경우에만 해당 스테이션의 수치값을 사용했습니다.')
y = para(page, y + 6, '같은 시각의 선후 관계는 확인하기 어려워 해당 스테이션의 수치값을 결측으로 처리했습니다. '
         'L3 측정값 245개와 날짜값, Id는 모델 입력에서 제외했습니다. Response=1을 실제 불량으로 사용했습니다.')
heading(page, y + 21, 'L3 진입 전임을 확인할 수 없어 가린 값')
masks = split['masked_values']
y = table(page, y + 36, ('가린 조건', '원래 수치값이 있던 셀'),
          [('스테이션 시각 누락', f"{masks['missing']:,}"),
           ('스테이션 마지막 시각이 L3 첫 관측과 동일', f"{masks['equal']:,}"),
           ('스테이션 마지막 시각이 L3 첫 관측보다 늦음', f"{masks['later']:,}")],
          (340, 171), numeric=(1,), row_height=27)
y = para(page, y + 26, f"하나 이상의 값이 가려진 제품은 {split['masked_rows']:,}건입니다. "
         f"L0-L2에 사용 가능한 수치값이 하나도 없는 {split['rows_with_no_features']:,}건도 "
         'L3 첫 관측 시각이 있으면 평가에 포함했습니다.')
heading(page, y + 18, '모델별 결측값 처리')
y = para(page, y + 44, '부스팅은 결측값을 유지했습니다. 랜덤포레스트는 Train 열별 최솟값보다 1 작은 값으로 '
         '대체했습니다. 두 모델 모두 스케일링 없이 같은 시간순 구간에서 비교했습니다.')
if split['missing_train_columns']:
    y = para(page, y + 5, f"Train에서 전부 결측인 열 {split['missing_train_columns']}개의 "
             '랜덤포레스트 대체값은 -1로 고정했습니다.')

for index, page in enumerate(document, start=1):
    page.draw_line((LEFT, 784), (RIGHT, 784), color=LINE, width=0.7)
    text(page, LEFT, 806, 'L3 진입 전 불량 예측 모델 튜닝', 9, color=MUTED)
    text(page, RIGHT, 806, f'{index} / {len(document)}', 9, color=MUTED, end=True)
document.subset_fonts()
output = args.output
output.parent.mkdir(parents=True, exist_ok=True)
document.save(output, garbage=4, deflate=True)
document.close()
with pdf.open(output) as checked:
    page_count = len(checked)
    assert page_count == 5 + sum(bool(family['ranking']) for family in families)
    for index, page in enumerate(checked, start=1):
        content = page.get_text()
        assert f'{index} / {page_count}' in content
        assert 'L3 진입 전 불량 예측 모델 튜닝' in content
print(f'Rendered {page_count} pages, {output.stat().st_size:,} bytes.')
