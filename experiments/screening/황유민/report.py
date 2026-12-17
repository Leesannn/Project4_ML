from collections import Counter
from fractions import Fraction
import itertools
import json
from pathlib import Path

import pymupdf as pdf


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'review.pdf'
W, H = 595, 842
LEFT, RIGHT = 42, 553
INK = (0.08, 0.16, 0.26)
BODY = (0.17, 0.25, 0.34)
MUTED = (0.30, 0.38, 0.45)
BLUE = (0.06, 0.31, 0.49)
PALE = (0.91, 0.95, 0.98)
ROW = (0.97, 0.98, 0.99)
LINE = (0.82, 0.87, 0.91)
WHITE = (1, 1, 1)
FONT_FILES = {'regular': Path('C:/Windows/Fonts/malgun.ttf'),
              'bold': Path('C:/Windows/Fonts/malgunbd.ttf')}
FONTS = {face: pdf.Font(fontfile=str(path)) for face, path in FONT_FILES.items()}
DOC = pdf.open()
DOC.set_metadata({'title': '제조데이터 불량 탐지 F1 모델 비교', 'subject': '시간순 검증 F1 기준 모델 비교'})


def load(name):
    return json.loads((ROOT / name).read_text(encoding='utf-8'))


def number(value):
    return f'{value:,}'


def pct(value, precision=4):
    return '계산 불가' if value is None else f'{100 * value:.{precision}f}%'


def f1_number(value):
    return '계산 불가' if value is None else f'{value:.4f}'


def f1_key(score):
    numerator = 2 * score['tp']
    denominator = numerator + score['fp'] + score['fn']
    return Fraction(numerator, denominator) if denominator else None


def validation_key(score):
    f1 = f1_key(score)
    actual = score['tp'] + score['fn']
    return (f1 if f1 is not None else Fraction(-1),
            Fraction(score['tp'], actual) if actual else Fraction(-1))


def undefined_reason(metrics):
    labels = {'f1': 'F1', 'recall': '재현율', 'precision': '정밀도', 'fpr': '오탐률'}
    return '  /  '.join(f'{labels[name]} 계산 불가 ({reason})'
                        for name, reason in metrics['undefined'].items())


def rectangle(page, x0, y0, x1, y1, color):
    page.draw_rect(pdf.Rect(x0, y0, x1, y1), color=None, fill=color)


def rule(page, y):
    page.draw_line((LEFT, y), (RIGHT, y), color=LINE, width=0.7)


def text(page, x, y, value, size=10, face='regular', color=BODY, align='left'):
    value = str(value)
    width = FONTS[face].text_length(value, fontsize=size)
    if align == 'right':
        x -= width
    assert x >= 35 and x + width <= W - 35, (x, width, value)
    page.insert_text((x, y), value, fontsize=size, fontname=face, color=color)


def paragraph(page, y, value, size=10, limit=RIGHT - LEFT, color=BODY):
    words = value.split()
    lines = []
    current = ''
    for word in words:
        draft = f'{current} {word}' if current else word
        if current and FONTS['regular'].text_length(draft, fontsize=size) > limit:
            lines.append(current)
            current = word
        else:
            current = draft
    lines.append(current)
    for line in lines:
        text(page, LEFT, y, line, size, color=color)
        y += size * 1.65
    return y


def new_page(label, title, subtitle):
    page = DOC.new_page(width=W, height=H)
    for face, path in FONT_FILES.items():
        page.insert_font(fontname=face, fontfile=str(path))
    rectangle(page, LEFT, 37, LEFT + 27, 41, BLUE)
    text(page, LEFT, 59, label, 9, 'bold', BLUE)
    text(page, LEFT, 93, title, 24, 'bold', INK)
    text(page, LEFT, 118, subtitle, 10, color=MUTED)
    return page


def heading(page, y, title):
    text(page, LEFT, y, title, 14, 'bold', INK)


def table(page, top, headers, rows, widths, right_columns=(), row_height=30, highlighted=(),
          size=9.5, column_pad=8):
    assert sum(widths) == RIGHT - LEFT
    boundaries = list(itertools.accumulate(widths, initial=LEFT))
    rectangle(page, LEFT, top, RIGHT, top + 27, INK)
    for index, label in enumerate(headers):
        is_number = index in right_columns
        x = boundaries[index + 1] - column_pad if is_number else boundaries[index] + column_pad
        text(page, x, top + 17, label, min(size, 9.3), 'bold', WHITE, 'right' if is_number else 'left')
    y = top + 27
    for i, row in enumerate(rows):
        fill = PALE if i in highlighted else ROW if i % 2 == 0 else WHITE
        rectangle(page, LEFT, y, RIGHT, y + row_height, fill)
        for index, value in enumerate(row):
            is_number = index in right_columns
            x = boundaries[index + 1] - column_pad if is_number else boundaries[index] + column_pad
            text(page, x, y + row_height * 0.64, value, size,
                 'bold' if i in highlighted else 'regular',
                 BLUE if i in highlighted else BODY, 'right' if is_number else 'left')
        y += row_height
    rule(page, y)
    return y


def values(metrics):
    fpr = metrics['fpr']
    return (f1_number(metrics['f1']), pct(metrics['recall'], 2), pct(metrics['precision'], 2),
            pct(fpr, 4 if fpr is not None and fpr < 0.01 else 2),
            *(number(metrics[key]) for key in ('tp', 'fn', 'fp', 'tn')))


def validation_winner(model):
    return model['winner']['validation']


def param_value(value):
    if isinstance(value, dict):
        return '{' + ', '.join(f'{key}: {val}' for key, val in value.items()) + '}'
    return str(value)


def param_line(params):
    return '  /  '.join(f'{key}={param_value(value)}' for key, value in params.items())


def verify_metrics(metrics, split):
    assert metrics['tp'] + metrics['fn'] == split['positive']
    assert metrics['fp'] + metrics['tn'] == split['count'] - split['positive']
    actual = split['positive']
    normal = split['count'] - actual
    assert metrics['recall'] == (metrics['tp'] / actual if actual else None)
    predicted = metrics['tp'] + metrics['fp']
    assert metrics['precision'] == (metrics['tp'] / predicted if predicted else 0.0 if actual else None)
    f1 = f1_key(metrics)
    assert metrics['f1'] == (float(f1) if f1 is not None else None)
    assert metrics['fpr'] == (metrics['fp'] / normal if normal else None)
    assert set(metrics['undefined']) == {key for key in ('f1', 'recall', 'precision', 'fpr')
                                         if metrics[key] is None}


split = load('split.json')
result = load('results.json')
assert result['primary'] == 'f1' and result['tiebreak'] == 'recall'
models = result['models']
top = [model for model in models if 'test' in model]
ranks = Counter(model['rank'] for model in models if 'rank' in model)
assert len(models) == 5 and len({model['key'] for model in models}) == 5
for model in models:
    attempts = model['attempts']
    assert model['state'] == 'complete'
    additional = sum(item['phase'] == 'extended' for item in attempts)
    assert model['extension']['state'] == 'complete' and additional <= 1
    assert len(attempts) == result['broad_count'] + (result['refined_count'] if model['winner'] else 0) + additional
    assert len({json.dumps(item['params'], sort_keys=True) for item in attempts}) == len(attempts)
    assert 'random_state' not in model['fixed']
    if model['winner']:
        anchor = model['refinement']['anchor']
        broad = [item for item in attempts if item['phase'] == 'broad' and 'validation' in item]
        expected_anchor = max(broad, key=lambda item: (*validation_key(item['validation']), -item['candidate']))
        assert anchor == expected_anchor['candidate']
        assert model['winner']['full_params'].get('random_state') is None
assert sum(part['count'] for part in split['splits'].values()) + split['missing_time_rows'] == split['input_rows']
previous_key = None
for i, model in enumerate((entry for entry in models if entry['winner']), start=1):
    winner = validation_winner(model)
    verify_metrics(winner, split['splits']['Validation'])
    completed = [item for item in model['attempts'] if 'validation' in item]
    for attempt in completed:
        verify_metrics(attempt['validation'], split['splits']['Validation'])
    expected_winner = max(completed, key=lambda item: (*validation_key(item['validation']), -item['candidate']))
    assert expected_winner['candidate'] == model['winner']['candidate']
    current_key = validation_key(winner)
    if previous_key != current_key:
        if previous_key is not None:
            assert previous_key > current_key
        expected_rank = i
    assert model['rank'] == expected_rank
    previous_key = current_key
    assert ('test' in model) == (expected_rank <= 2)
    if expected_rank <= 2:
        verify_metrics(model['test'], split['splits']['Test'])

page = new_page('하이퍼파라미터 자동 탐색', '제조데이터 불량 탐지 F1 모델 비교',
                'Response=1 불량 탐지  |  제조 원본 train  |  시간순 60 / 20 / 20')
heading(page, 155, 'Validation 불량 F1 순위')
rank_rows = []
for model in models:
    if model['winner']:
        rank = model['rank']
        label = f'공동 {rank}' if ranks[rank] > 1 else str(rank)
        rank_rows.append((label, model['model'], *values(validation_winner(model))))
    else:
        rank_rows.append(('-', model['model'], '측정 불가', '-', '-', '-', '-', '-', '-', '-'))
table(page, 169, ('순위', '모델', '불량 F1', '재현율', '정밀도', '오탐률', 'TP', 'FN', 'FP', 'TN'),
      rank_rows, (37, 135, 46, 46, 46, 46, 36, 36, 42, 41), right_columns=tuple(range(2, 10)),
      size=8.5, column_pad=6,
      highlighted=tuple(i for i, model in enumerate(models) if model.get('rank', 99) <= 2))
paragraph(page, 371,
          '불량 F1은 2 × TP / (2 × TP + FP + FN)으로 계산했습니다. '
          'F1이 같으면 불량 재현율이 높은 모델이 우선합니다. '
          '오탐률은 실제 정상 제품 중 불량으로 판정한 비율입니다.',
          size=9, color=MUTED)

heading(page, 427, '시간순 데이터 분할')
data_rows = []
for name, part in split['splits'].items():
    data_rows.append((name, number(part['count']), number(part['positive']),
                      pct(part['positive'] / part['count'], 4), f"{part['first']:g} ~ {part['last']:g}"))
table(page, 441, ('구간', '전체 건수', '불량 건수', '불량 비율', '기준 시각 범위'), data_rows,
      (104, 103, 98, 86, 120), right_columns=(1, 2, 3, 4))
y = paragraph(page, 585,
              f"train_numeric.csv와 train_date.csv의 원본 {number(split['input_rows'])}건을 Id로 연결했습니다. "
              "날짜가 모두 비어 있는 "
              f"{number(split['missing_time_rows'])}건(불량 {number(split['missing_time_positive'])}건)을 제외했습니다.")
y = paragraph(page, y + 6,
              '제품별 마지막 관측 날짜값으로 정렬하고, 같은 시각은 Id 오름차순으로 정렬했습니다. '
              '경계에서 같은 시각이 이어지며, 시각 범위는 원본 수치 단위로 표시했습니다.')
y = paragraph(page, y + 6,
              f"수치 특성 {split['feature_count']}개를 사용했습니다. 날짜 특성은 분할에만 썼으며 "
              "Test는 원본 train의 마지막 20%입니다. 모델과 설정을 확정한 뒤 상위 모델만 Test에서 평가했습니다.")
paragraph(page, y + 6,
          '원본 두 파일부터 새로 실행했습니다. 난수 시드는 지정하지 않았습니다. '
          '모델별로 넓게 탐색한 뒤 Validation에서 불량 F1이 가장 높았던 조합 주변을 추가로 탐색했습니다.',
          size=9, color=MUTED)

for model in top:
    winner = model['winner']
    metrics = model['test']
    validation = validation_winner(model)
    rank = model['rank']
    label = f'공동 {rank}위' if ranks[rank] > 1 else f'{rank}위'
    page = new_page(f"Validation {label}", model['model'],
                    f"{model['estimator']}  |  선택된 탐색 조합 {winner['candidate']}")
    rectangle(page, LEFT, 147, RIGHT, 231, PALE)
    text(page, LEFT + 16, 171, 'Validation 불량 F1', 10, 'bold', BLUE)
    text(page, LEFT + 16, 207, f1_number(validation['f1']), 24, 'bold', INK)
    text(page, LEFT + 270, 171, '최종 Test 불량 F1', 10, 'bold', BLUE)
    text(page, LEFT + 270, 207, f1_number(metrics['f1']), 24, 'bold', INK)

    heading(page, 264, '검증 및 Test 혼동행렬 집계')
    table(page, 278, ('구간', '불량 F1', '재현율', '정밀도', '오탐률', 'TP', 'FN', 'FP', 'TN'),
          [('Validation', *values(validation)), ('Test', *values(metrics))],
          (66, 53, 50, 50, 50, 46, 46, 75, 75), right_columns=tuple(range(1, 9)),
          size=9, column_pad=6, highlighted=(1,))
    summary = f"Test 불량 {number(metrics['tp'] + metrics['fn'])}건 중 {number(metrics['tp'])}건을 검출했고 " +              f"{number(metrics['fn'])}건을 놓쳤습니다. 정상 제품 {number(metrics['fp'])}건을 불량으로 잘못 판정했습니다."
    reasons = ' '.join(f'{name} {undefined_reason(row)}' for name, row in
                       (('Validation', validation), ('Test', metrics)) if row['undefined'])
    paragraph(page, 386, f'{summary} {reasons}' if reasons else summary)
    heading(page, 430, '실제 적용한 하이퍼파라미터')
    configs = sorted(winner['full_params'].items())
    half = (len(configs) + 1) // 2
    for i in range(half):
        row = configs[i:i + 1] + configs[i + half:i + half + 1]
        for column, (name, value) in enumerate(row):
            x = LEFT + column * 258
            y = 469 + i * 22
            if i % 2 == 0:
                rectangle(page, x, y - 14, x + 251, y + 5, ROW)
            text(page, x + 6, y, name, 9, 'bold')
            text(page, x + 245, y, param_value(value), 9, align='right')
    y = max(615, 482 + half * 22)
    heading(page, y, '전처리 및 판정')
    preprocessing = '결측 수치값은 0으로 치환했습니다.'
    if model['key'] == 'logistic':
        preprocessing += ' Train에서 구한 특성별 최대 절댓값으로 스케일링했습니다.'
    else:
        preprocessing += ' 스케일링은 적용하지 않았습니다.'
    y = paragraph(page, y + 25, preprocessing)
    paragraph(page, y + 6, '불량 확률이 0.5 이상이면 Response=1로 판정했습니다. '
              '선정된 Train 학습 모델 그대로 Test를 평가했습니다.')

for model in models:
    page = new_page('하이퍼파라미터 탐색', '후보별 검증 F1',
                    f"초기 {result['broad_count']}개 · 주변 {result['refined_count']}개  "
                    "|  조건부 가중치 추가  |  임계값 0.5")
    y = 157
    done = sum('validation' in attempt for attempt in model['attempts'])
    failed = len(model['attempts']) - done
    heading(page, y, model['model'])
    text(page, RIGHT, y, f"시도 {len(model['attempts'])}  ·  성공 {done}  ·  실패 {failed}",
         8.8, color=MUTED, align='right')
    if model['fixed']:
        y = paragraph(page, y + 19, '고정 설정  ' + param_line(model['fixed']), size=8.5, color=MUTED)
    else:
        y += 20
    if model['refinement']:
        y = paragraph(page, y, f"추가 탐색 기준 조합 {model['refinement']['anchor']}", size=8.5, color=MUTED)
    if model['extension']['anchor'] is not None:
        y = paragraph(page, y, f"가중치 상향 기준 조합 {model['extension']['anchor']}", size=8.5, color=MUTED)
    for attempt in model['attempts']:
        selected = model['winner'] and model['winner']['candidate'] == attempt['candidate']
        phase = {'broad': '초기', 'local': '주변', 'extended': '가중치 상향'}[attempt['phase']]
        prefix = f"조합 {attempt['candidate']} · {phase}" + (' · 선정' if selected else '')
        rectangle(page, LEFT, y - 4, RIGHT, y + 15, PALE if selected else ROW)
        text(page, LEFT + 7, y + 9, prefix, 9, 'bold', BLUE if selected else INK)
        if 'validation' in attempt:
            metric = attempt['validation']
            f1, recall, precision, fpr, tp, fn, fp, tn = values(metric)
            text(page, RIGHT - 7, y + 9,
                 f"F1 {f1}    재현율 {recall}    정밀도 {precision}    오탐률 {fpr}",
                 8.6, 'bold' if selected else 'regular', align='right')
            y = paragraph(page, y + 28, f'TP {tp}  /  FN {fn}  /  FP {fp}  /  TN {tn}', size=8.5, color=MUTED)
            if metric['undefined']:
                y = paragraph(page, y, undefined_reason(metric), size=8, color=MUTED)
        else:
            text(page, RIGHT - 7, y + 9, '학습 또는 평가 실패', 9, align='right')
            y += 28
        y = paragraph(page, y, param_line(attempt['params']), size=8.2, color=MUTED)
        if 'error' in attempt:
            y = paragraph(page, y, attempt['error'], size=8, color=MUTED)
        noteworthy = [warning for warning in attempt.get('warnings', [])
                      if warning.startswith('ConvergenceWarning')]
        if noteworthy:
            y = paragraph(page, y, '수렴 경고 발생. 해당 후보 점수는 실행 결과를 기록했습니다.',
                          size=8, color=MUTED)
        y += 6
    if not model['winner']:
        paragraph(page, y + 7, '순위 계산 불가. 측정 가능한 Validation F1을 얻지 못했습니다.', size=9)

page = new_page('평가 기준', '탐색과 순위 규칙',
                f"Response=1 기준  |  판정 임계값 0.5  |  scikit-learn {result['sklearn']}")
heading(page, 154, '하이퍼파라미터 탐색')
y = paragraph(page, 177,
              '초기 후보는 불량 가중치 없음, 낮은 가중치, 더 높은 가중치를 비교하도록 구성했습니다. '
              '행 수와 특성 수에 맞춰 트리 깊이, 개수, 부스팅 반복 수를 제한했습니다.')
y = paragraph(page, y + 5,
              '초기 F1 1위 조합에서 불량 가중치를 조정한 후보와 모델별 깊이·반복 수·정규화 설정 중 하나를 '
              '조정한 후보를 각각 추가했습니다. 각 모델 안에서 조합은 한 번씩 실행했습니다.')
y = paragraph(page, y + 5,
              '그 시점의 최적 조합이 불량 가중치 8 이상이고 재현율이 10% 미만이면, '
              '불량 가중치를 두 배로 한 미실행 후보를 1개 더 검증했습니다.')
y = paragraph(page, y + 5,
              '모든 모델에서 수치 결측값을 0으로 대체했습니다. 로지스틱 회귀만 '
              'Train에서 구한 특성별 최대 절댓값으로 스케일링했습니다.')

heading(page, y + 14, '평가 지표')
y = table(page, y + 28, ('지표', '계산식', '해석'), [
    ('불량 F1', '2 × TP / (2 × TP + FP + FN)', '불량 검출과 오탐을 함께 반영'),
    ('불량 재현율', 'TP / (TP + FN)', '실제 불량 중 검출한 비율'),
    ('불량 정밀도', 'TP / (TP + FP)', '불량 판정 중 실제 불량 비율'),
    ('정상 제품 오탐률', 'FP / (FP + TN)', '실제 정상 중 불량 판정을 받은 비율'),
], (105, 175, 231), row_height=25)
y = paragraph(page, y + 22,
              '실제 불량이 있고 불량 예측이 0건이면 정밀도와 F1은 0으로 기록했습니다. '
              '다른 지표에서 분모가 0이면 계산 불가로 표시했습니다.')
heading(page, y + 14, '최적 조합 선택과 최종 평가')
y = paragraph(page, y + 37,
              'Validation F1은 반올림 전 값으로 비교했습니다. F1 동률이면 재현율을 비교했습니다. '
              '두 값이 같으면 모델 간은 공동 순위, 모델 내부는 먼저 실행한 후보를 적용했습니다. '
              '공동 순위 다음은 앞선 모델 수에 1을 더해 매겼습니다.')
y = paragraph(page, y + 5,
              '최적값은 각 모델에서 실행한 탐색 범위 안에서 선택했습니다. 1위 또는 2위에 해당하는 모델은 '
              '확정한 Train 학습 모델과 전처리를 그대로 사용해 Test에서 평가했습니다.')
if any(model.get('checkpoint_recovered') for model in models):
    paragraph(page, y + 8,
              '히스토그램 그래디언트 부스팅의 완료 상태 저장 중 파일 접근 충돌이 발생했습니다. '
              '이미 기록된 다섯 후보의 검증 결과를 사용해 완료 상태를 복구했습니다.', size=9, color=MUTED)

for i, page in enumerate(DOC):
    rule(page, 790)
    text(page, LEFT, 811, '제조데이터 불량 탐지 F1 모델 비교', 9, color=MUTED)
    text(page, RIGHT, 811, f'{i + 1} / {len(DOC)}', 9, color=MUTED, align='right')
DOC.subset_fonts()
DOC.save(OUTPUT, garbage=4, deflate=True)
DOC.close()

with pdf.open(OUTPUT) as checked:
    overview = checked[0].get_text()
    assert '제조데이터 불량 탐지 F1 모델 비교' in overview and '시간순 데이터 분할' in overview
    for model in models:
        assert model['model'] in overview
    for i, page in enumerate(checked):
        page.get_pixmap(matrix=pdf.Matrix(1.3, 1.3), alpha=False).save(ROOT / f'report-page-{i+1}.png')
    print(f'Verified and rendered {len(checked)} pages, {OUTPUT.stat().st_size:,} bytes.')
