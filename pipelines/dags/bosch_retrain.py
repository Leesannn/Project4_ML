"""A4 재학습 작업 순서표: 드리프트 확인 → 재학습 → 승격·보류 심사 → (승격이면) API 다시 불러오기. 담당: 김형준.

- 드리프트 요약: DRIFT_SUMMARY (P4 황유민의 리포트에서 뽑은 JSON). 기준은 DRIFT_THRESHOLDS(JSON).
- 재학습 명령: RETRAIN_CMD. 새 버전을 등록하고 마지막 줄에 {"version": N}을 찍는다.
- 심사 지표: 모델 버전 태그 PROMOTE_METRIC(기본 val_recall_at_5), 차이 PROMOTE_MARGIN 넘게 높아야 승격.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from airflow.sdk import dag, task

from pipelines import ops_tasks
from serving import alerts

DRIFT_SUMMARY = os.getenv("DRIFT_SUMMARY", "evidence/drift/latest_summary.json")
DRIFT_THRESHOLDS = json.loads(os.getenv("DRIFT_THRESHOLDS", '{"drift_share": 0.3, "missing_rate_change": 0.05}'))
RETRAIN_CMD = os.getenv("RETRAIN_CMD", "")
METRIC = os.getenv("PROMOTE_METRIC", "val_recall_at_5")
MARGIN = float(os.getenv("PROMOTE_MARGIN", "0.007"))  # 안내서: 상위 5% 재현율의 우연한 흔들림 약 ±0.7%p


def retrain_failed(context):
    ti = context["ti"]
    alerts.notify_ops("retrain_failed", f"{ti.dag_id}.{ti.task_id}", "운영 모델은 그대로. 로그 확인",
                      error=str(context.get("exception"))[:300], run_id=context["run_id"])


@dag(dag_id="bosch_retrain", schedule=None, catchup=False, tags=["bosch", "A4"],
     default_args={"retries": 1, "on_failure_callback": retrain_failed})
def bosch_retrain():
    @task.short_circuit
    def drift_check():
        over = ops_tasks.drift_exceeded(DRIFT_SUMMARY, DRIFT_THRESHOLDS)
        ops_tasks.write_evidence("drift_check", {"summary": DRIFT_SUMMARY, "thresholds": DRIFT_THRESHOLDS},
                                 {"retrain_if_any_over": True}, {"over": over})
        return bool(over)  # False면 아래 작업을 건너뛴다

    @task
    def retrain():
        if not RETRAIN_CMD:
            raise ops_tasks.CheckFailed("RETRAIN_CMD가 비어 있습니다")
        return ops_tasks.run_retrain(RETRAIN_CMD)

    @task
    def judge(version):
        v = ops_tasks.judge_and_promote(version, metric=METRIC, margin=MARGIN)
        if v["decision"] == "promote":
            v["reload"] = ops_tasks.reload_api()
            alerts.notify_ops("model_promoted", "bosch_retrain", "새 champion으로 운영 중",
                              version=version, previous=v["champion"])
        else:
            alerts.notify_ops("model_held", "bosch_retrain", "기존 champion 유지", challenger=version,
                              champion=v["champion"])
        return v

    judge(drift_check() >> retrain())


dag_obj = bosch_retrain()

if __name__ == "__main__":
    dag_obj.test()
