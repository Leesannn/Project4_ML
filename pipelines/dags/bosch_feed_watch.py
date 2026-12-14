"""A3 감시 작업 순서표: 피드 확인 → (실패 시 재시도) → 최종 실패 알림 / 정상 재개 기록. 담당: 김형준.

- 피드 누락·형식 오류면 FEED_RETRIES번, FEED_RETRY_SECONDS 간격으로 다시 확인한다.
- 재시도를 다 써도 실패하면 운영 실패 채널로 알림을 보낸다(on_failure_callback은 마지막 실패에서만 불린다).
- 재시도 끝에 성공하면 '정상 재개' 알림과 증빙을 남긴다.
"""
import os
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from airflow.sdk import dag, get_current_context, task

from pipelines import ops_tasks
from serving import alerts

FEED_DIR = os.getenv("FEED_DIR", "data/feed")
RETRIES = int(os.getenv("FEED_RETRIES", "3"))
RETRY_SECONDS = int(os.getenv("FEED_RETRY_SECONDS", "30"))


def final_failure_alert(context):
    ti = context["ti"]
    err = context.get("exception")
    alerts.notify_ops("pipeline_failed", f"{ti.dag_id}.{ti.task_id}", "피드·API 상태를 확인하고 원인 해소 후 다시 실행",
                      tries=ti.try_number, error=str(err)[:300], run_id=context["run_id"])
    ops_tasks.write_evidence("feed_failure", {"task": ti.task_id, "feed_dir": FEED_DIR},
                             {"retries": RETRIES, "final_alert": True},
                             {"tries": ti.try_number, "error": str(err)[:300], "alert_sent": True})


def _record(kind, result):
    ti = get_current_context()["ti"]
    tries = ti.try_number
    if tries > 1:  # 재시도 끝에 성공 = 정상 재개
        alerts.notify_ops("pipeline_resumed", f"{ti.dag_id}.{ti.task_id}", "조치 없음(정상 재개)", tries=tries)
        ops_tasks.write_evidence("feed_resume", {"task": ti.task_id, "feed_dir": FEED_DIR},
                                 {"resumed": True}, {"tries": tries, "result": result})
    return {"kind": kind, "tries": tries, **result}


@dag(dag_id="bosch_feed_watch", schedule=None, catchup=False, tags=["bosch", "A3"],
     default_args={"retries": RETRIES, "retry_delay": timedelta(seconds=RETRY_SECONDS),
                   "on_failure_callback": final_failure_alert})
def bosch_feed_watch():
    @task
    def check_feed():
        return _record("feed", ops_tasks.check_feed(FEED_DIR, int(os.getenv("FEED_MAX_AGE_SECONDS", "600"))))

    @task
    def check_api():
        h = ops_tasks.check_api()
        return _record("api", {"version": h["version"]})

    check_feed() >> check_api()


dag_obj = bosch_feed_watch()

if __name__ == "__main__":
    dag_obj.test()
