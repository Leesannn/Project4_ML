"""알림 두 채널: 불량 위험(risk)과 운영 실패(ops). 담당: 김형준.

모든 알림은 먼저 ALERT_LOG(기본 logs/alerts.jsonl)에 한 줄로 남기고, 채널 주소가 있으면 그곳에도 보낸다.
채널 주소는 환경 변수 ALERT_WEBHOOK_RISK, ALERT_WEBHOOK_OPS (Slack 수신 웹훅 형식 {"text": ...}).
주소가 없으면 기록만 남긴다. 실제 주소는 코드나 git에 넣지 않는다.

메시지 모양(팀 약속): 시각, 종류, 부품 또는 작업, 조치.
"""
import json
import os
import threading
from datetime import datetime, timezone

import httpx

CHANNELS = {"risk": "불량 위험", "ops": "운영 실패"}
_lock = threading.Lock()


def _log_path():
    return os.getenv("ALERT_LOG", "logs/alerts.jsonl")


def send(channel, kind, target, action, **detail):
    """channel: 'risk' | 'ops', kind: 알림 종류, target: 부품 번호 또는 작업 이름, action: 사람이 할 조치."""
    if channel not in CHANNELS:
        raise ValueError(f"알 수 없는 채널: {channel}")
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "channel": channel, "kind": kind,
           "target": str(target), "action": action, **detail}
    url = os.getenv(f"ALERT_WEBHOOK_{channel.upper()}")
    if url:
        text = f"[{CHANNELS[channel]}] {kind} · {target} · 조치: {action}"
        if detail:
            text += " · " + ", ".join(f"{k}={v}" for k, v in detail.items())
        try:
            r = httpx.post(url, json={"text": text}, timeout=5)
            rec["delivered"] = r.status_code < 300
        except httpx.HTTPError as e:
            rec["delivered"] = False
            rec["delivery_error"] = type(e).__name__
    else:
        rec["delivered"] = None  # 주소 없음: 기록만
    path = _log_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with _lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def notify_risk(part_id, score, decision, model_version, reason=None):
    """예측 기능(/predict)이 '재검사' 판정을 낸 부품마다 부르는 함수."""
    return send("risk", "defect_risk", part_id, "L3 진입 전 재검사", score=round(float(score), 6),
                decision=decision, model_version=model_version, **({"reason": reason} if reason else {}))


def notify_ops(kind, job, action, **detail):
    """작업 실패·재개·롤백 같은 운영 알림."""
    return send("ops", kind, job, action, **detail)
