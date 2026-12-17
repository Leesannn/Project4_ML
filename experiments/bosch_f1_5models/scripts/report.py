import argparse
import json
import os
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


NAVY = colors.HexColor('#14293E')
INK = colors.HexColor('#20364A')
TEAL = colors.HexColor('#0A625F')
MUTED = colors.HexColor('#466076')
LINE = colors.HexColor('#D5E0E9')
LIGHT = colors.HexColor('#F2F6F9')
HILITE = colors.HexColor('#E1F1ED')
WHITE = colors.white
PAGE_W, PAGE_H = A4
MARGIN = 38
WIDTH = PAGE_W - 2 * MARGIN - 12
MODEL_NAMES = {'dt': '결정나무', 'rf': '랜덤포레스트', 'lr': '로지스틱 회귀',
               'hist': '히스토그램 그래디언트 부스팅', 'extra': '엑스트라 트리'}
METRIC_LABELS = {'f1': '불량 F1', 'recall': '재현율', 'precision': '정밀도', 'fpr': '오탐률'}
METRIC_ORDER = tuple(METRIC_LABELS) + ('tp', 'fn', 'fp', 'tn')


def p(text, size=9.3, leading=None, color=INK, bold=False, align=TA_LEFT, cjk=True):
    style = ParagraphStyle('report', fontName='MalgunBold' if bold else 'Malgun', fontSize=size,
                           leading=leading or size * 1.5, textColor=color, alignment=align,
                           wordWrap='CJK' if cjk else 'LTR', splitLongWords=True)
    return Paragraph(text, style)


def plain(text, *args, **kwargs):
    return p(escape(str(text)), *args, **kwargs)


def title(kicker, name, sub):
    return [plain(kicker, 9.5, color=TEAL, bold=True), Spacer(1, 5),
            plain(name, 23, leading=31, color=NAVY, bold=True), Spacer(1, 5),
            plain(sub, 9.5, color=MUTED), Spacer(1, 17)]


def heading(text):
    return [Spacer(1, 13), plain(text, 12, color=NAVY, bold=True), Spacer(1, 6)]


def equation_count(value):
    return f'{value:,}'


def measure(key, values):
    value = values[key]
    if value is None:
        return '계산 불가'
    if key == 'f1':
        return f'{value:.6f}'
    if key in METRIC_LABELS:
        return f'{value:.4%}'
    return equation_count(value)


def table(headers, body, ratios, numeric=(), emphasize=(), body_size=8.5, padding=5):
    def cell(value, index, header):
        align = TA_RIGHT if index in numeric else TA_LEFT
        if isinstance(value, Paragraph):
            return value
        return plain(value, body_size if not header else 8.2, color=WHITE if header else INK,
                     bold=header, align=align)

    grid = [[cell(value, index, True) for index, value in enumerate(headers)]]
    grid.extend([[cell(value, index, False) for index, value in enumerate(row)] for row in body])
    relative = sum(ratios)
    widget = Table(grid, colWidths=[WIDTH * ratio / relative for ratio in ratios],
                   repeatRows=1, hAlign='LEFT')
    style = [('BACKGROUND', (0, 0), (-1, 0), NAVY), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
             ('LEFTPADDING', (0, 0), (-1, -1), 6), ('RIGHTPADDING', (0, 0), (-1, -1), 6),
             ('TOPPADDING', (0, 0), (-1, -1), padding), ('BOTTOMPADDING', (0, 0), (-1, -1), padding),
             ('ROWBACKGROUNDS', (0, 1), (-1, -1), [WHITE, LIGHT]),
             ('LINEBELOW', (0, -1), (-1, -1), 0.5, LINE)]
    for column in numeric:
        style.extend([('LEFTPADDING', (column, 0), (column, -1), 3),
                      ('RIGHTPADDING', (column, 0), (column, -1), 4)])
    for row in emphasize:
        style += [('BACKGROUND', (0, row), (-1, row), HILITE)]
    widget.setStyle(TableStyle(style))
    return widget


def foot(note):
    return [Spacer(1, 5), plain(note, 8.5, color=MUTED)]


def page_frame(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(TEAL)
    canvas.rect(MARGIN + 6, PAGE_H - 29, 33, 3, fill=1, stroke=0)
    canvas.setStrokeColor(LINE)
    canvas.line(MARGIN + 6, 36, PAGE_W - MARGIN - 6, 36)
    canvas.setFont('Malgun', 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN + 6, 22, '제조데이터  /  불량 분류 모델 비교')
    canvas.drawRightString(PAGE_W - MARGIN - 6, 22, f'{doc.page:02d}')
    canvas.restoreState()


def overview(story, data):
    meta = data['data']
    ordered = data['validation_order']
    all_keys = ordered + [key for key in data['models'] if key not in ordered]
    story.extend(title('실험 결과', '제조데이터 불량 분류 모델 비교',
                       '시간순 60:20:20 분할 · Validation 불량 F1 기준 · 판정 임계값 0.5'))
    story.extend(heading('데이터와 시간순 분할'))
    story.append(plain(f"train_numeric.csv와 train_date.csv를 Id로 연결한 원본은 {meta['source_rows']:,}행이며, "
                       f"이 중 불량(Response=1) {meta['source_positives']:,}건을 확인했다. 날짜 특성 "
                       f"{meta['date_columns']:,}개 중 결측이 아닌 최댓값을 기준 시각으로 사용했다. "
                       f"기준 시각 누락으로 {meta['excluded_rows']:,}행을 제외했다(불량 {meta['excluded_positives']:,}건)."))
    story.append(Spacer(1, 8))
    split_rows = []
    for phase, stats in meta['splits'].items():
        split_rows.append([phase.capitalize(), f"{stats['rows']:,}", f"{stats['positives']:,}",
                           f"{stats['positives']/stats['rows']:.4%}", f"{stats['start']:.2f} ~ {stats['end']:.2f}"])
    story.append(table(['분할', '행 수', '불량 건수', '불량 비율', '기준 시각 범위'], split_rows,
                       [1.05, 1, .85, .9, 1.6], numeric=(1, 2, 3, 4), padding=6))
    story.extend(foot('기준 시각과 Id를 차례로 오름차순 정렬하고, 누적 60%와 80% 지점에서 분할했다. '
                      '시각은 원본 수치 단위 그대로 표시했으며 동일 시각은 양쪽 분할에 나타날 수 있다.'))
    story.extend(heading('다섯 모델의 Validation 순위'))
    ranks = []
    featured = []
    for index, key in enumerate(all_keys, 1):
        model = data['models'][key]
        measured = model.get('validation')
        label = p(f"<b>{MODEL_NAMES[key]}</b><br/>{escape(model['model'])}", 7.8, leading=11.5)
        ranks.append([model.get('rank', '미확정'), label,
                      *([measure(k, measured) for k in METRIC_ORDER] if measured else ['계산 불가'] * 8)])
        if model.get('rank', 99) in (1, 2):
            featured.append(index)
    story.append(table(['순위', '모델', '불량 F1', '재현율', '정밀도', '오탐률', 'TP', 'FN', 'FP', 'TN'], ranks,
                       [29, 133, 53, 52, 50, 48, 28, 28, 34, 45], numeric=tuple(range(2, 10)),
                       emphasize=featured, body_size=8.2, padding=6))
    story.extend(foot('반올림 전 Validation F1과 재현율을 차례로 비교했다. 후보가 두 지표에서 같으면 먼저 실행한 후보를 택했다. '
                      '모델이 두 지표에서 같으면 공동 순위를 적용했다.'))
    story.extend(heading('학습 및 판정 기준'))
    story.append(plain(f"모든 후보는 Train의 수치 특성 {meta['numeric_columns']:,}개를 사용했다. Id는 행 연결과 정렬에, "
                       '날짜 특성은 시간 분할에 사용했다. 제품의 불량 예측 확률 P(Response=1)이 0.5 이상이면 불량으로 판정했다. '
                       '탐색 후보와 최종 순위는 Validation으로 확정하고, 1위 또는 2위에 해당하는 모델의 Train 학습 상태로 Test를 평가했다.'))
    story.extend(foot(f"scikit-learn {next(iter(data['models'].values()))['version']} · random_state 및 별도 난수 시드 미설정. "
                      'F1은 0~1 수치, 재현율·정밀도·오탐률은 백분율로 표시했다.'))


def parameter(value):
    if isinstance(value, dict):
        return '{' + ', '.join(f'{key}: {item}' for key, item in value.items()) + '}'
    return str(value)


def prep_ko(name):
    if name == 'hist':
        return ('수치 특성의 NaN을 유지했다. 모델이 Train에서 히스토그램 구간과 결측값의 분기 방향을 학습했다. '
                '입력은 float32이며 스케일링은 생략했다.')
    core = '수치 특성에 결측값 -2를 상수로 대체한 뒤 각 값에 2를 더해 대체값을 0으로 표현했다. 입력은 float32 희소 행렬로 구성했다.'
    if name == 'lr':
        return core + ' Train에서 적합한 StandardScaler(with_mean=False)로 각 열의 스케일을 조정했다.'
    return core + ' 스케일링은 생략했다.'


def finalist(story, key, model):
    story.append(PageBreak())
    story.extend(title(f"Validation {model['rank']}위", MODEL_NAMES[key],
                       f"{model['model']} · 선택 후보 #{model['best_attempt']} · P(Response=1) ≥ 0.5"))
    story.extend(heading('Validation 및 Test 평가'))
    rows = []
    for phase in ('validation', 'test'):
        result = model.get(phase)
        rows.append([phase.capitalize(), *([measure(k, result) for k in METRIC_ORDER] if result else ['미측정'] * 8)])
    story.append(table(['분할', '불량 F1', '재현율', '정밀도', '오탐률', 'TP', 'FN', 'FP', 'TN'], rows,
                       [80, 65, 59, 59, 59, 37, 37, 39, 53], numeric=range(1, 9), emphasize=(2,), padding=7))
    story.extend(foot('혼동행렬에서 TP는 검출 불량, FN은 놓친 불량, FP는 정상 제품 오탐, TN은 정상 판정이다.'))
    if 'test_error' in model:
        story.extend(foot(f"Test 미측정 사유 · {model['test_error']}"))
    reasons = {'f1': '실제 불량과 불량 예측이 모두 0건', 'recall': '실제 불량이 0건',
               'precision': '실제 불량과 불량 예측이 모두 0건', 'fpr': '실제 정상이 0건'}
    for phase in ('validation', 'test'):
        for metric in model.get(phase, {}).get('undefined', {}):
            story.extend(foot(f'{phase.capitalize()} {METRIC_LABELS[metric]} 계산 불가 · {reasons[metric]}'))
    story.extend(heading('학습에 사용한 하이퍼파라미터'))
    pairs = list(model['best_params'].items())
    half = (len(pairs) + 1) // 2
    settings = []
    for index, (name, value) in enumerate(pairs[:half]):
        tail = pairs[index + half] if index + half < len(pairs) else ('', '')
        settings.append([name, parameter(value), tail[0], parameter(tail[1])])
    story.append(table(['이름', '값', '이름', '값'], settings, [1.55, 1, 1.55, 1], padding=4.3))
    story.extend(heading('전처리와 Test 적용'))
    story.append(plain(prep_ko(key)))
    story.extend(foot('Train에서 적합을 마친 동일 모델과 전처리로 두 분할의 확률을 계산했다. 임계값은 0.5다.'))


def actual_range(trials, params):
    result = []
    for name in params:
        options = list(dict.fromkeys(parameter(trial['params'][name]) for trial in trials))
        if name == 'class_weight':
            options = [value.replace('{0: 1, 1: ', '불량 ').replace('}', '') for value in options]
        result.append(f'{name} = ' + ' / '.join(options))
    return '  ·  '.join(result)


def audit_block(story, key, model):
    trials = model['trials']
    errors = [trial for trial in trials if 'error' in trial]
    stories = [plain(f"{MODEL_NAMES[key]}  /  {model['model']}", 12, color=NAVY, bold=True), Spacer(1, 3),
               plain(f'시도 {len(trials)}건  ·  성공 {len(trials) - len(errors)}건  ·  실패 {len(errors)}건'
                     + (f"  ·  선택 #{model['best_attempt']}" if model['best_attempt'] else '  ·  순위 미확정'),
                     9, color=TEAL, bold=True)]
    if trials:
        names = list(trials[0]['params'])
        explored = actual_range(trials, names)
        stories.extend(foot('탐색값 · ' + explored))
    if model['fixed']:
        stories.extend(foot('고정값 · ' + '  ·  '.join(f'{name}={parameter(value)}' for name, value in model['fixed'].items())))
    stories.append(Spacer(1, 6))
    rows = []
    for trial in trials:
        identifier = trial['attempt']
        stage = '초기' if trial['stage'] == 'wide' else '추가'
        settings = ' · '.join(f'{name}={parameter(value)}' for name, value in trial['params'].items())
        if 'error' in trial:
            settings += f" · 실패 사유 {trial['error']}"
        values = trial.get('metrics')
        labels = ['실패'] + [''] * 7
        if values:
            labels = [measure(k, values) for k in METRIC_ORDER]
        rows.append([p(f'#{identifier}<br/>{stage}', 7.7, leading=10.6),
                     plain(settings, 7.65, leading=10.4), *labels])
    stories.append(table(['시도', '실제 설정', 'F1', '재현율', '정밀도', '오탐률', 'TP', 'FN', 'FP', 'TN'], rows,
                         [40, 188, 47, 45, 44, 43, 25, 25, 36, 39], numeric=range(2, 10),
                         emphasize=(model['best_attempt'],) if model['best_attempt'] else (), body_size=7.55, padding=4))
    notes = {}
    for trial in trials:
        for warning in trial.get('warnings', []):
            warning_type = warning.split(':', 1)[0]
            hit_limit = 'ITERATIONS REACHED LIMIT' in warning
            notes.setdefault((warning_type, hit_limit), []).append(trial['attempt'])
        for metric, reason in trial.get('metrics', {}).get('undefined', {}).items():
            stories.extend(foot(f"#{trial['attempt']} {METRIC_LABELS[metric]} 계산 불가 · {reason}"))
    for (category, hit_limit), attempts in notes.items():
        which = ', '.join(f'#{attempt}' for attempt in attempts)
        if hit_limit:
            reason = f"{model['fixed']['solver']}가 반복 한도 {model['fixed']['max_iter']}회에 도달했다. 반환된 모델로 Validation을 평가했다."
        elif category == 'ConvergenceWarning':
            reason = '수렴 경고가 발생했다. 반환된 모델로 Validation을 평가했다.'
        else:
            reason = category
        stories.extend(foot(f'학습 경고 {which} · {reason}'))
    story.append(KeepTogether(stories))


def audit(story, data):
    groups = [('dt', 'rf'), ('lr', 'extra'), ('hist',)]
    for index, group in enumerate(groups, 1):
        story.append(PageBreak())
        story.extend(title(f'튜닝 기록 {index} / {len(groups)}', '모델별 탐색 기록',
                           '후보 1~3은 넓게 탐색했다. 후보 4~5는 그 시점의 Validation 최적 설정에서 확장했다.'))
        for position, key in enumerate(group):
            if position:
                story.append(Spacer(1, 17))
            audit_block(story, key, data['models'][key])
        if index == 1:
            story.extend(foot('직접 지정한 조합에서는 정상 가중치를 1로 두었다. balanced는 Train의 클래스 빈도 역수를 적용한다. '
                              'None은 클래스별 별도 가중치 미적용이다.'))
        if index == len(groups):
            story.extend(heading('Validation 지표 산식'))
            story.append(p('불량 F1 = 2 × TP / (2 × TP + FP + FN)<br/>'
                           '불량 재현율 = TP / (TP + FN)<br/>'
                           '불량 정밀도 = TP / (TP + FP)<br/>'
                           '정상 제품 오탐률 = FP / (FP + TN)'))
            story.extend(foot('실제 불량이 있고 불량 예측이 0건이면 정밀도와 F1을 0으로 기록했다. '
                              '그 외 지표의 분모가 0이면 계산 불가로 표시했다.'))


def render(data, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(target), pagesize=A4, rightMargin=MARGIN, leftMargin=MARGIN,
                            topMargin=44, bottomMargin=49, title='제조데이터 불량 분류 모델 비교',
                            subject='시간순 Validation 순위, Test 성능 및 자동 튜닝 기록', author='')
    story = []
    overview(story, data)
    for key in data['validation_order']:
        model = data['models'][key]
        if model['rank'] <= 2:
            finalist(story, key, model)
    audit(story, data)
    doc.build(story, onFirstPage=page_frame, onLaterPages=page_frame)
    print(target)


if __name__ == '__main__':
    windows_fonts = Path(os.environ['WINDIR']) / 'Fonts' if 'WINDIR' in os.environ else None
    parser = argparse.ArgumentParser(description='Render a Korean PDF from a saved final.json.')
    parser.add_argument('results_json', type=Path)
    parser.add_argument('output_pdf', type=Path)
    parser.add_argument('--regular-font', type=Path, default=windows_fonts / 'malgun.ttf' if windows_fonts else None)
    parser.add_argument('--bold-font', type=Path, default=windows_fonts / 'malgunbd.ttf' if windows_fonts else None)
    args = parser.parse_args()
    if not all(font is not None and font.is_file() for font in (args.regular_font, args.bold_font)):
        parser.error('provide Korean TrueType fonts with --regular-font and --bold-font')
    pdfmetrics.registerFont(TTFont('Malgun', str(args.regular_font)))
    pdfmetrics.registerFont(TTFont('MalgunBold', str(args.bold_font)))
    pdfmetrics.registerFontFamily('Malgun', normal='Malgun', bold='MalgunBold', italic='Malgun', boldItalic='MalgunBold')
    data = json.loads(args.results_json.read_text(encoding='utf-8'))
    render(data, args.output_pdf)
