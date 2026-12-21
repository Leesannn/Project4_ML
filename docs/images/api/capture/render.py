"""실제 호출 결과(저장된 응답 파일)를 터미널 모양 HTML로 만든다. 요청의 측정값(records)은 Kaggle 데이터라 개수만 표시."""
import json, html, sys
from pathlib import Path
C = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(exist_ok=True)
J = lambda p: json.loads((C / p).read_text())
pp = lambda o: json.dumps(o, ensure_ascii=False, indent=2)
ex = J("examples.json")
def req_summary(r):
    return pp({"part_id": r["part_id"], "checkpoint": r["checkpoint"], "cutoff": r["cutoff"],
               "records": f"<원본 측정·날짜 {len(r['records'])}칸 (Kaggle 데이터라 생략)>"})
bad = json.loads((C / "bad_resp.txt").read_text().split("\nHTTP")[0])
for p in bad["problems"]: p["got"] = f"<보낸 기록 {len(p['got'])}칸 생략>"
metrics = "\n".join(l for l in (C / "metrics.txt").read_text().splitlines() if "_created" not in l)
pages = {
 "api_health_model": [("curl -s localhost:8000/health", pp(J("health.json"))),
                      ("curl -s localhost:8000/model", pp(J("model.json")))],
 "api_predict": [("curl -s -X POST localhost:8000/predict -d @불량부품_2325957_l3_entry.json", "# 요청 요약 (실제 불량 부품 2325957, Test 구간 — 결과표 시연 사례)\n" + req_summary(ex["recheck"]["request"]) + "\n\n# 응답 (HTTP 200)\n" + pp(ex["recheck"]["response"])),
                 ("curl -s -X POST localhost:8000/predict -d @정상부품_l3_entry.json", "# 요청 요약 (실제 정상 부품, Test 구간)\n" + req_summary(ex["pass"]["request"]) + "\n\n# 응답 (HTTP 200)\n" + pp(ex["pass"]["response"]))],
 "api_predict_422": [("curl -s -X POST localhost:8000/predict -d @지점시각과_같은_기록.json", "# 응답 (HTTP 422)\n" + pp(bad))],
 "api_reload": [("curl -s -X POST localhost:8000/reload   # 토큰 없음", "HTTP 401  {\"detail\": \"X-Reload-Token이 맞지 않습니다\"}"),
                ("# MLflow: bosch-l3-risk champion v1 → v2 (NaN 랜덤포레스트, 공용 v2와 같은 역할)\ncurl -s -X POST localhost:8000/reload -H 'X-Reload-Token: ***'", pp(J("reload1.json"))),
                ("# MLflow: champion v2 → v1 (롤백)\ncurl -s -X POST localhost:8000/reload -H 'X-Reload-Token: ***'", pp(J("reload2.json")))],
 "api_metrics": [("curl -s localhost:8000/metrics | grep '^bosch_' | grep -v _bucket", metrics)],
}
CSS = """body{margin:0;background:#0d1117;font-family:'D2Coding','Menlo',monospace;}
.win{margin:24px;border-radius:10px;overflow:hidden;border:1px solid #30363d;background:#161b22}
.bar{height:30px;background:#21262d;display:flex;align-items:center;padding-left:12px;gap:8px}
.bar i{width:12px;height:12px;border-radius:50%;display:inline-block}
.bar span{color:#8b949e;font:13px -apple-system,sans-serif;margin-left:12px}
pre{margin:0;padding:16px 20px;color:#c9d1d9;font-size:14px;line-height:1.5;white-space:pre-wrap;word-break:break-all}
.cmd{color:#7ee787}.cmt{color:#8b949e}"""
for name, blocks in pages.items():
    body = ""
    for cmd, res in blocks:
        lines = "".join(f'<span class="{"cmt" if l.startswith("#") else "cmd"}">{"" if l.startswith("#") else "$ "}{html.escape(l)}</span>\n' for l in cmd.splitlines())
        res_h = "\n".join(f'<span class="cmt">{html.escape(l)}</span>' if l.startswith("# ") else html.escape(l) for l in res.splitlines())
        body += lines + res_h + "\n\n"
    (out / f"{name}.html").write_text(f'<!doctype html><meta charset="utf-8"><style>{CSS}</style><div class="win"><div class="bar"><i style="background:#ff5f56"></i><i style="background:#ffbd2e"></i><i style="background:#27c93f"></i><span>bosch 예측 API · localhost:8000 (실제 호출 결과)</span></div><pre>{body.rstrip()}</pre></div>', encoding="utf-8")
print("ok", list(pages))
