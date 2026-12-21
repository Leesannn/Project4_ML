"""Prometheus 지표: GET /metrics. 담당: 박은서.

/predict 요청 수, 응답 시간, HTTP 오류(4xx·5xx)를 모은다. 값은 serving/predict.py 의 라우트 감싸개가 요청마다 남긴다.
app.py 를 고치지 않도록 predict.router 에 붙어서 함께 등록된다(uvicorn serving.app:app, 포트 8000, 경로 /metrics).

지표
    bosch_predict_requests_total{status, decision}       /predict 요청 수. status=HTTP 코드, decision=RECHECK·PASS·HOLD·none
    bosch_predict_request_duration_seconds{status}        /predict 응답 시간 히스토그램(_bucket, _sum, _count)
    (prometheus_client 기본 지표: process_*, python_gc_* 등)

PromQL 예
    초당 요청 수        sum(rate(bosch_predict_requests_total[5m]))
    5xx 비율            sum(rate(bosch_predict_requests_total{status=~"5.."}[5m])) / sum(rate(bosch_predict_requests_total[5m]))
    4xx 건수(1시간)     sum(increase(bosch_predict_requests_total{status=~"4.."}[1h]))
    응답 시간 95%       histogram_quantile(0.95, sum by (le) (rate(bosch_predict_request_duration_seconds_bucket[5m])))
"""
from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS = Counter("bosch_predict_requests", "/predict 요청 수 (HTTP 코드·판정별)", ["status", "decision"])
DURATION = Histogram("bosch_predict_request_duration_seconds", "/predict 응답 시간(초)", ["status"],
                     buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0))


def observe(status: int, decision: str | None, seconds: float) -> None:
    REQUESTS.labels(status=str(status), decision=decision or "none").inc()
    DURATION.labels(status=str(status)).observe(seconds)


router = APIRouter(tags=["운영"])


@router.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
