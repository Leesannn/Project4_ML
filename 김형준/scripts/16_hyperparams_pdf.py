# ==============================================================================
#  하이퍼파라미터 PDF 만들기 (reports/hyperparams.json → reports/hyperparams.pdf)
#  scripts/16_hyperparams_pdf.py      .venv/bin/python scripts/16_hyperparams_pdf.py
#  먼저 15_export_hyperparams.py 를 실행해 JSON 을 만들어 두어야 합니다.
#  PDF 변환은 설치된 Google Chrome 의 인쇄 기능(headless)을 씁니다.
# ==============================================================================
import os, json, html, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT)

D = json.loads(Path("reports/hyperparams.json").read_text(encoding="utf-8"))
E = lambda s: html.escape(str(s))

# 설정값 쉬운 설명
WHAT = {
    "strategy": "무엇을 보고 답할지. most_frequent = 무조건 가장 흔한 답(정상)",
    "max_depth": "나무가 질문을 최대 몇 단계까지 할지. 클수록 세밀하지만 외워 버리기 쉬움",
    "random_state": "무작위 순서를 고정하는 번호. 같으면 누가 돌려도 같은 결과",
    "seed": "무작위 순서를 고정하는 번호. 같으면 누가 돌려도 같은 결과",
    "max_iter": "공부를 최대 몇 번 반복할지 (부스팅은 나무 개수)",
    "n_estimators": "나무를 몇 그루 심을지. 많을수록 안정적이지만 느림",
    "n_jobs": "CPU를 몇 개 쓸지. -1 = 전부",
    "learning_rate": "한 번에 얼마나 크게 고칠지. 작을수록 천천히, 꼼꼼히",
    "early_stopping": "점수가 안 오르면 일찍 멈출지. False = 끝까지 공부",
    "objective": "무엇을 맞히는 문제인지. binary = 불량/정상 둘 중 하나",
    "num_leaves": "나무 하나가 가질 수 있는 끝 가지 수. 클수록 복잡한 규칙",
    "min_data_in_leaf": "끝 가지 하나에 최소 몇 개 부품이 있어야 하는지. 클수록 우연한 규칙을 덜 배움",
    "feature_fraction": "나무마다 칸(특징)을 몇 %만 골라 쓸지",
    "bagging_fraction": "나무마다 부품을 몇 %만 골라 쓸지",
    "bagging_freq": "부품 골라 쓰기를 몇 번째 나무마다 새로 할지",
    "num_boost_round": "나무를 몇 그루 차례로 키울지",
    "verbose": "진행 메시지를 얼마나 출력할지 (-1 = 안 함)",
    "deterministic": "같은 설정이면 항상 같은 결과가 나오게 함",
    "force_row_wise": "계산 방식 고정 (결과 재현용)",
    "num_threads": "CPU를 몇 개 쓸지",
}

models = D["모델"]
skl = sorted([m for m in models if "시간순 AUC" in m], key=lambda m: -m["시간순 AUC"])
lgb = [m for m in models if "시간순 AUC" not in m]

def param_rows(d):
    return "".join(f"<tr><td class='mono'>{E(k)}</td><td class='mono'>{E(json.dumps(v, ensure_ascii=False))}</td>"
                   f"<td>{E(WHAT.get(k, ''))}</td></tr>" for k, v in d.items())

summary = "".join(
    f"<tr><td>{E(m['모델'])}</td><td class='mono small'>{E(', '.join(f'{k}={json.dumps(v)}' for k, v in m['직접 바꾼 값'].items() if k not in ('random_state', 'n_jobs')))}</td>"
    f"<td class='num'>{m['시간순 AUC']:.3f}</td><td class='num'>{m['시간순 AP']:.4f}</td><td class='num'>{m['상위5% 잡은 불량']}</td>"
    f"<td class='num muted'>{m['무작위 AUC (참고용, 부풀려짐)']:.3f}</td></tr>" for m in skl)

detail = ""
for m in skl + lgb:
    score = (f"시간 순 AUC <b>{m['시간순 AUC']:.3f}</b> · AP {m['시간순 AP']:.4f} · 재검사 5% 안에서 잡은 불량 {m['상위5% 잡은 불량']}개"
             if "시간순 AUC" in m else E(m.get("참고 점수", "")))
    detail += (f"<div class='card'><h3>{E(m['모델'])} <span class='cls'>{E(m['클래스'])}</span></h3>"
               f"<p class='meta'>전처리: {E(m['전처리'])}<br>{score}</p>"
               f"<table class='params'><tr><th>설정</th><th>값</th><th>쉬운 뜻</th></tr>{param_rows(m['직접 바꾼 값'])}</table></div>")

C = D["공통 조건"]
common = "".join(f"<tr><th>{E(k)}</th><td>{E(json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v)}</td></tr>"
                 for k, v in C.items())

doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>Bosch 불량 예측 · 하이퍼파라미터 공유</title>
<style>
@font-face {{ font-family: P; src: url("file://{Path.home()}/Library/Fonts/Pretendard-Regular.otf"); }}
@font-face {{ font-family: P; font-weight: 700; src: url("file://{Path.home()}/Library/Fonts/Pretendard-Bold.otf"); }}
@page {{ size: A4; margin: 16mm 14mm; }}
body {{ font-family: P, "Apple SD Gothic Neo", sans-serif; color: #1f1f1f; font-size: 10pt; line-height: 1.55; }}
h1 {{ font-size: 19pt; margin: 0 0 2mm; }} h2 {{ font-size: 13pt; margin: 7mm 0 2mm; border-bottom: 1.5px solid #2a6fdb; padding-bottom: 1mm; }}
h3 {{ font-size: 11pt; margin: 0 0 1mm; }} .sub {{ color: #666; margin: 0 0 4mm; }}
table {{ border-collapse: collapse; width: 100%; margin: 2mm 0; }}
th, td {{ border: 1px solid #ddd; padding: 1.4mm 2mm; text-align: left; vertical-align: top; }}
th {{ background: #f3f5f9; font-weight: 700; }} .num {{ text-align: right; white-space: nowrap; }}
.mono {{ font-family: Menlo, monospace; font-size: 8.5pt; }} .small {{ font-size: 8pt; }} .muted {{ color: #888; }}
.note {{ background: #fff7e6; border-left: 3px solid #f0a020; padding: 2.5mm 3.5mm; margin: 3mm 0; }}
.card {{ border: 1px solid #e3e3e3; border-radius: 2mm; padding: 3mm 3.5mm; margin: 3mm 0; break-inside: avoid; }}
.cls {{ font-weight: 400; color: #888; font-size: 9pt; }} .meta {{ margin: 0 0 1.5mm; color: #444; font-size: 9pt; }}
.params td:nth-child(3) {{ color: #555; }} .common th {{ width: 24%; }}
pre {{ background: #f5f5f5; padding: 2.5mm; border-radius: 1.5mm; font-size: 8.5pt; }}
</style></head><body>
<h1>Bosch 불량 예측 · 하이퍼파라미터 공유</h1>
<p class="sub">각자 학습한 모델의 설정값 비교용 · 모델 7개 · 같은 데이터, 같은 시험지 기준</p>

<div class="note"><b>하이퍼파라미터란?</b> 모델이 공부를 시작하기 <b>전에</b> 사람이 정해 주는 설정값입니다.
예: 나무를 몇 그루 심을지, 질문을 몇 단계까지 할지. 공부하면서 모델이 스스로 찾는 값과는 다릅니다.<br>
<b>주의:</b> 아래 값은 튜닝(여러 값을 시험해 고르기)으로 찾은 최적값이 아니라, 처음 정한 <b>시작값</b>입니다.</div>

<h2>1. 한눈에 보기 (시간 순 AUC 높은 순)</h2>
<table><tr><th>모델</th><th>정한 값 (seed·CPU 제외)</th><th>AUC</th><th>AP</th><th>상위 5%<br>잡은 불량</th><th>무작위 AUC<br>(참고)</th></tr>{summary}
<tr><td>{E(lgb[0]['모델'])}</td><td class='mono small'>learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.3, bagging_fraction=0.8, 300회</td><td class='num'>0.560</td><td class='num'>0.0151</td><td class='num'>-</td><td class='num muted'>-</td></tr></table>
<p class="small muted">AUC 0.5 = 동전 던지기, 1.0 = 완벽 · AP = 위험 순으로 골랐을 때 불량이 앞에 모인 정도(무작위면 약 0.004) ·
상위 5% = 시험지 236,616개 중 위험해 보이는 11,830개를 재검사할 때 잡은 불량(전체 964개) · 무작위 AUC는 섞어서 나눈 부풀려진 값</p>

<h2>2. 공통 조건 (이 조건을 맞춰야 점수 비교가 공정함)</h2>
<table class="common">{common}</table>

<h2>3. 모델별 설정값과 뜻</h2>
{detail}

<h2>4. 팀원이 값을 바꿔 볼 때</h2>
<ul>
<li>나누는 방식(시작 시각 기준 앞 80% / 뒤 20%)과 특징 817칸은 그대로 두고 설정값만 바꿉니다.</li>
<li>점수는 <b>시간 순 AUC와 상위 5% 잡은 불량</b>으로 비교합니다. 섞어서 나눈 점수는 부풀려져서 비교에 쓰지 않습니다.</li>
<li>바꿔 볼 만한 값: 나무 모델은 max_depth · n_estimators, 부스팅은 learning_rate · max_iter · num_leaves · min_data_in_leaf.</li>
<li>6종 모두 0.53~0.57에 모여 있어서, 설정값보다 <b>새 단서(특징)</b>가 점수를 더 크게 바꿀 가능성이 큽니다.</li>
</ul>
<pre>cd ~/Desktop/4차
.venv/bin/python scripts/13_more_models.py        # 모델 6종 학습·채점 (약 10분)
.venv/bin/python scripts/15_export_hyperparams.py # 설정값 JSON·CSV
.venv/bin/python scripts/16_hyperparams_pdf.py    # 이 PDF</pre>
</body></html>"""

src = Path("reports/hyperparams.html"); src.write_text(doc, encoding="utf-8")
chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                f"--print-to-pdf={ROOT / 'reports/hyperparams.pdf'}", src.resolve().as_uri()],
               check=True, capture_output=True)
print("저장: reports/hyperparams.pdf")
