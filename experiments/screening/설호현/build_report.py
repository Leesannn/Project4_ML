"""Build the Korean F1 comparison report from a completed run's results.json."""

import argparse
from collections import Counter
from datetime import date
from html import escape
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


MARGIN = 38
WIDTH = A4[0] - 2 * MARGIN - 12

INK = colors.HexColor('#172B39')
SUBTEXT = colors.HexColor('#425964')
TEAL = colors.HexColor('#125E63')
LINE = colors.HexColor('#D2E0E3')
STRIPE = colors.HexColor('#F2F7F8')
HIGHLIGHT = colors.HexColor('#DCEFEF')
WHITE = colors.white

NAMES = {
    'DecisionTreeClassifier': '결정나무',
    'RandomForestClassifier': '랜덤포레스트',
    'LogisticRegression': '로지스틱 회귀',
    'HistGradientBoostingClassifier': '히스토그램 그래디언트 부스팅',
    'ExtraTreesClassifier': '엑스트라 트리',
}
METRICS = ('f1', 'recall', 'precision', 'fpr')
METRIC_LABELS = dict(zip(METRICS, ('F1', '재현율', '정밀도', '오탐률')))
METRIC_HEADERS = tuple(METRIC_LABELS.values())
COUNTS = ('tp', 'fn', 'fp', 'tn')


def style(name, size, leading, color=INK, bold=False, alignment=TA_LEFT, before=0, after=0):
    return ParagraphStyle(name, fontName='Malgun-Bold' if bold else 'Malgun', fontSize=size,
                          leading=leading, textColor=color, alignment=alignment,
                          spaceBefore=before, spaceAfter=after, wordWrap='CJK')


STYLES = {
    'title': style('Title', 25, 34, bold=True, after=9),
    'section': style('Section', 13, 18, TEAL, bold=True, before=14, after=7),
    'subsection': style('Subsection', 10, 14, TEAL, bold=True, before=10, after=5),
    'body': style('Body', 10, 16, after=7),
    'note': style('Note', 8.65, 13.5, SUBTEXT, after=6),
    'cell': style('Cell', 8.35, 12.1),
    'number': style('Number', 8.0, 11.5, alignment=TA_RIGHT),
    'center': style('Center', 8.1, 11.5, alignment=TA_CENTER),
    'head': style('Header', 8.3, 11.8, WHITE, bold=True, alignment=TA_CENTER),
}


def p(value, kind='body'):
    return Paragraph('<br/>'.join(escape(line) for line in str(value).split('\n')), STYLES[kind])


def table(headers, rows, widths, *, numbers=(), centered=(), highlight=(), tight=False):
    content = [[p(label, 'head') for label in headers]]
    for row in rows:
        content.append([p(value, 'number' if col in numbers else 'center' if col in centered else 'cell')
                        for col, value in enumerate(row)])
    heights = 4 if tight else 6
    t = Table(content, colWidths=[w * WIDTH / sum(widths) for w in widths], hAlign='LEFT', repeatRows=1)
    commands = [
        ('BACKGROUND', (0, 0), (-1, 0), TEAL),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [WHITE, STRIPE]),
        ('LINEBELOW', (0, -1), (-1, -1), .6, LINE),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), heights),
        ('BOTTOMPADDING', (0, 0), (-1, -1), heights),
    ]
    commands.extend(('BACKGROUND', (0, index + 1), (-1, index + 1), HIGHLIGHT) for index in highlight)
    t.setStyle(TableStyle(commands))
    return t


def metrics(row):
    if row is None:
        return ['미측정'] * 4
    return [
        ('계산 불가' if row[key] is None else f'{row[key]:.6f}' if key == 'f1' else f'{row[key]:.4%}')
        for key in METRICS
    ]


def counts(row):
    return ['-'] * 4 if row is None else [f'{row[key]:,}' for key in COUNTS]


def metric_notes(record, labels):
    for key, label in labels:
        for metric, reason in record.get(key, {}).get('missing', {}).items():
            yield f'{label} {METRIC_LABELS[metric]} 계산 불가 · {reason}'


def rank_text(rank, repeated):
    if rank is None:
        return '미확정'
    return f'공동 {rank}위' if repeated[rank] > 1 else f'{rank}위'


def show(value):
    if isinstance(value, dict):
        return '{' + ', '.join(f'{key}: {entry}' for key, entry in value.items()) + '}'
    return str(value)


def draw_frame(canvas, doc):
    width, height = A4
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(.6)
    canvas.line(MARGIN + 6, height - 41, width - MARGIN - 6, height - 41)
    canvas.line(MARGIN + 6, 41, width - MARGIN - 6, 41)
    canvas.setFont('Malgun-Bold', 8.5)
    canvas.setFillColor(TEAL)
    canvas.drawString(MARGIN + 6, height - 32, 'BOSCH  /  제조데이터 불량 예측')
    canvas.setFont('Malgun', 8)
    canvas.setFillColor(SUBTEXT)
    canvas.drawString(MARGIN + 6, 27, f'{doc.report_date:%Y.%m.%d}   ·   시간순 60:20:20   ·   불량 판정 임계값 0.5')
    canvas.drawRightString(width - MARGIN - 6, 27, str(doc.page))


def summary_page(result, repeated):
    stats = result['data']
    flow = [p('제조데이터 불량 예측 모델 비교', 'title'),
            p('Validation 불량 F1 기준으로 다섯 분류 모델을 비교했습니다.'),
            p('데이터와 시간순 분할', 'section'),
            p(f'원본 train_numeric.csv와 train_date.csv를 Id로 1:1 연결했습니다. 전체 {stats["original_rows"]:,}건 중 '
              f'기준 시각이 없는 {stats["excluded_rows"]:,}건을 제외했으며, 그중 불량은 {stats["excluded_defects"]:,}건입니다.'),
            p(f'제품별 마지막 유효 날짜를 기준 시각으로 사용했습니다. 기준 시각과 Id를 차례로 오름차순 정렬한 '
              f'{stats["original_rows"] - stats["excluded_rows"]:,}건을 60:20:20으로 나눴습니다. '
              f'60%와 80% 위치의 소수점 이하는 버렸습니다. 학습 입력은 원본 수치 특성 {stats["feature_count"]}개이며, '
              'Id와 Response는 입력에서 제외하고 날짜 값은 분할에만 사용했습니다.', 'note')]
    split_rows = [(name, f'{s["rows"]:,}', f'{s["defects"]:,}', f'{s["defects"] / s["rows"]:.4%}',
                   f'{s["first_time"]:.12g} ~ {s["last_time"]:.12g}') for name, s in stats['splits'].items()]
    flow.append(table(('구간', '행 수', '불량 건수', '불량 비율', '기준 시각 범위 · 원본 단위'),
                      split_rows, (82, 83, 78, 87, 180), numbers=(1, 2, 3)))
    flow.extend([p('다섯 모델의 Validation 순위', 'section'),
                 p('Response=1 확률이 0.5 이상이면 불량으로 판정했습니다. F1, 재현율 순으로 반올림 전 값을 비교했습니다.', 'note')])
    ranked = []
    for row in result['models']:
        ranked.append([rank_text(row['rank'], repeated), NAMES[row['model']], *metrics(row['validation']), *counts(row['validation'])])
    found = {row['model'] for row in result['models']}
    ranked.extend([['미확정', NAMES[model], *metrics(None), *counts(None)] for model in NAMES.keys() - found])
    flow.append(table(('순위', '모델', *METRIC_HEADERS, 'TP', 'FN', 'FP', 'TN'), ranked,
                      (39, 101, 55, 53, 53, 53, 30, 31, 35, 48), numbers=tuple(range(2, 10)), centered=(0,),
                      highlight=[i for i, row in enumerate(result['models']) if row['rank'] in (1, 2)]))
    flow.extend([Spacer(1, 8),
                 p('TP는 탐지한 불량, FN은 놓친 불량, FP는 불량으로 판정한 정상, TN은 정상으로 판정한 정상입니다. '
                   '오탐률은 FP / (FP + TN)입니다. F1은 0~1 점수이며 나머지 비율은 퍼센트입니다.', 'note'),
                 p('후보의 F1과 재현율이 모두 같으면 먼저 실행한 후보를 선택했습니다. 모델끼리 두 지표가 모두 같으면 공동 순위를 '
                   '부여했으며, 다음 순위는 앞선 모델 수에 1을 더해 매겼습니다. Test에는 확정 순위 1위와 2위의 모든 모델을 적용했습니다.', 'note')])
    for row in result['models']:
        flow.extend(p(note, 'note') for note in metric_notes(row, [('validation', NAMES[row['model']])]))
    flow.extend(p(f'{NAMES[model]} 순위 미확정 · 검증 지표가 계산된 후보가 없습니다.', 'note') for model in NAMES.keys() - found)
    return flow


def detail_page(row, repeated, threshold):
    name = row['model']
    val, test = row['validation'], row.get('test')
    flow = [PageBreak(), p(f'{rank_text(row["rank"], repeated)} · {NAMES[name]}', 'title'),
            p(f'{name}  /  선택 후보 {row["id"]:02d}'), p('Validation과 최종 Test', 'section'),
            table(('구간', *METRIC_HEADERS), [('Validation', *metrics(val)), ('Test', *metrics(test))],
                  (114, 95, 95, 95, 95), numbers=(1, 2, 3, 4), highlight=(1,))]
    if test is None:
        flow.append(p(f'Test 미측정 · {row["test_failure"]}', 'note'))
    else:
        flow.extend(p(note, 'note') for note in metric_notes(row, [('validation', 'Validation'), ('test', 'Test')]))
    flow.extend([p('Validation과 Test 혼동행렬', 'section'),
                 table(('실제 상태', 'Validation\n정상 판정', 'Validation\n불량 판정', 'Test\n정상 판정', 'Test\n불량 판정'),
                       [('실제 정상', f'TN {val["tn"]:,}', f'FP {val["fp"]:,}',
                         f'TN {test["tn"]:,}' if test else '-', f'FP {test["fp"]:,}' if test else '-'),
                        ('실제 불량', f'FN {val["fn"]:,}', f'TP {val["tp"]:,}',
                         f'FN {test["fn"]:,}' if test else '-', f'TP {test["tp"]:,}' if test else '-')],
                       (108, 97, 97, 97, 97), numbers=(1, 2, 3, 4)),
                 p('전처리와 판정', 'section')])
    preparation = '수치형 결측값을 0으로 대체하고 float32로 변환했습니다.'
    if name == 'LogisticRegression':
        preparation += (' float64 CSR 행렬을 만들고 Train에서만 적합한 StandardScaler(with_mean=False)로 '
                        '열별 스케일을 적용했습니다.')
    elif name != 'HistGradientBoostingClassifier':
        preparation += ' 적합에는 CSC 희소 행렬을 사용했고, 예측에는 같은 값을 CSR 희소 행렬로 전달했습니다.'
    flow.append(p(f'{preparation} 불량 판정 임계값은 {threshold:g}입니다. Train에 적합한 모델과 전처리를 Test에 그대로 적용했습니다.'))
    flow.append(p('실제 사용한 하이퍼파라미터', 'section'))
    actual = sorted(((k, v) for k, v in row['actual_params'].items() if v != 'deprecated'),
                    key=lambda pair: (pair[0] not in row['params'], pair[0]))
    half = (len(actual) + 1) // 2
    right = actual[half:] + ([('', '')] if len(actual) % 2 else [])
    parameters = [(k1, show(v1), k2, show(v2)) for (k1, v1), (k2, v2) in zip(actual[:half], right)]
    flow.extend([table(('항목', '값', '항목', '값'), parameters, (145, 108, 145, 108), tight=True), Spacer(1, 7)])
    execution = f'후보 학습 및 Validation 평가 {row["seconds"]:.1f}초'
    if 'actual_iterations' in row:
        execution += f' · 실제 반복 {show(row["actual_iterations"])}'
    flow.append(p(execution, 'note'))
    return flow


def range_rows(records):
    keys = records[0]['params'].keys()
    varied, fixed = [], []
    for key in keys:
        raw = [row['params'][key] for row in records]
        unique = list(dict.fromkeys(show(value) for value in raw))
        if len(unique) == 1:
            fixed.append(f'{key}={unique[0]}')
        elif key == 'class_weight':
            weights = sorted(1 if weight is None else weight['1'] for weight in raw)
            actual = ', '.join(map(str, sorted(set(weights) - {1})))
            baseline = 'None / ' if 1 in weights else ''
            varied.append(f'class_weight   {baseline}불량 {actual}배')
        else:
            ordered = sorted(set(raw)) if all(isinstance(v, (int, float)) for v in raw) else unique
            varied.append(f'{key}   {", ".join(map(str, ordered))}')
    if fixed:
        varied.append('고정   ' + ', '.join(fixed))
    return '\n'.join(varied)


def search_pages(result):
    decision_tree = result['candidates']['DecisionTreeClassifier']
    has_stopped_attempt = any(row.get('failure', '').startswith('TimeLimit:') for row in decision_tree)
    stopped_note = ' 결정나무는 시간 초과 후보를 포함해 초기 5개 조합을 시도했습니다.' if has_stopped_attempt else ''
    flow = [PageBreak(), p('모델별 탐색 기록', 'title'),
            p(f'scikit-learn {result["sklearn_version"]} · 불량 확률 임계값 {result["threshold"]:g}'),
            p('모델별로 가중치 없는 기본형에 가까운 설정과 가중치를 적용한 설정을 포함해 초기 조합 4개를 비교했습니다. '
              '이 단계의 Validation F1과 재현율이 높은 후보 주변에서 클래스 가중치와 모델별 구조 설정을 바꿔 '
              '미실행 조합을 최대 3개 추가 학습했습니다. 정상 가중치는 1이며 난수 시드는 지정하지 않았습니다.'
              + stopped_note, 'note'),
            p('실제로 시도한 설정과 범위', 'section')]
    reports = []
    failures, notices = [], []
    for model, candidates in result['candidates'].items():
        failed = [row for row in candidates if 'failure' in row]
        failures.extend((model, row) for row in failed)
        notices.extend((model, row) for row in candidates if row.get('warnings'))
        label = NAMES[model] if model != 'HistGradientBoostingClassifier' else '히스토그램\n그래디언트 부스팅'
        reports.append((label, range_rows(candidates), len(candidates), len(candidates) - len(failed), len(failed)))
    flow.append(table(('모델', '하이퍼파라미터 및 실제 값', '시도', '성공', '실패'), reports,
                      (93, 315, 38, 38, 38), centered=(2, 3, 4), tight=True))
    if failures:
        flow.append(p('실패한 조합과 사유', 'section'))
        for model, row in failures:
            settings = ', '.join(f'{key}={show(value)}' for key, value in row['params'].items())
            flow.append(p(f'{NAMES[model]} 후보 {row["id"]:02d} · {row["failure"]}\n{settings}', 'note'))
    if notices:
        flow.append(p('학습 경고', 'section'))
        for model, row in notices:
            flow.append(p(f'{NAMES[model]} 후보 {row["id"]:02d} · ' + ' '.join(row['warnings']), 'note'))
    flow.extend([Spacer(1, 10),
                 p(f'원본 로딩 및 분할 {result["data"]["seconds"] / 60:.1f}분 · '
                   f'후보 학습과 Validation 및 최종 Test {result["seconds"] / 60:.1f}분', 'note')])
    return flow


def trial_pages(result):
    flow = []
    chosen = {row['model']: row['id'] for row in result['models']}
    for index, (name, candidates) in enumerate(result['candidates'].items()):
        if index % 3 == 0:
            flow.extend([PageBreak(), p('후보별 Validation 결과', 'title'),
                         p('강조된 행은 각 모델에서 선택된 후보입니다. 시간은 개별 학습과 검증 평가를 합한 값입니다.', 'note')])
        flow.append(p(NAMES[name], 'subsection'))
        trial_rows = [[f'{row["id"]:02d}', '초기' if row['phase'] == 'wide' else '추가',
                       *metrics(row.get('validation')), *counts(row.get('validation')), f'{row["seconds"]:.1f}']
                      for row in candidates]
        flow.append(table(('후보', '단계', *METRIC_HEADERS, 'TP', 'FN', 'FP', 'TN', '초'), trial_rows,
                          (34, 35, 56, 55, 55, 55, 34, 34, 46, 49, 43), numbers=tuple(range(2, 11)),
                          centered=(0, 1), tight=True,
                          highlight=[i for i, row in enumerate(candidates) if row['id'] == chosen.get(name)]))
        for row in candidates:
            flow.extend(p(note, 'note') for note in metric_notes(row, [('validation', f'후보 {row["id"]:02d}')]))
    return flow


def build(results_path, output, font_dir, report_date):
    if output.exists():
        raise FileExistsError(f'Report already exists: {output}')
    pdfmetrics.registerFont(TTFont('Malgun', font_dir / 'malgun.ttf'))
    pdfmetrics.registerFont(TTFont('Malgun-Bold', font_dir / 'malgunbd.ttf'))
    result = json.loads(results_path.read_text(encoding='utf-8'))
    repeated = Counter(row['rank'] for row in result['models'])
    flow = summary_page(result, repeated)
    for row in result['models']:
        if row['rank'] in (1, 2):
            flow.extend(detail_page(row, repeated, result['threshold']))
    flow.extend(search_pages(result))
    flow.extend(trial_pages(result))

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=55, bottomMargin=55, title='제조데이터 불량 예측 모델 비교',
                            subject='Validation 불량 F1 기반 모델 비교와 상위 모델 Test')
    doc.report_date = report_date
    doc.build(flow, onFirstPage=draw_frame, onLaterPages=draw_frame)
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True, type=Path, help='Completed run results.json')
    parser.add_argument('--output', required=True, type=Path, help='New PDF path')
    parser.add_argument('--font-dir', type=Path, default=Path('C:/Windows/Fonts'), help='Directory with Malgun TTF files')
    parser.add_argument('--report-date', type=date.fromisoformat, default=date.today(), help='Date shown in the PDF footer')
    args = parser.parse_args()
    build(args.results, args.output, args.font_dir, args.report_date)
