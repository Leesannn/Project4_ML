"""A5 롤백 작업 순서표: champion을 이전 버전으로 → /reload → /model과 모델 창고 대조 → 알림·증빙. 담당: 김형준.

수동 실행. params.sample에 대표 입력을 넣으면 /predict 응답의 버전까지 대조한다.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from airflow.sdk import Param, dag, get_current_context, task

from pipelines import ops_tasks
from serving import alerts


def rollback_failed(context):
    alerts.notify_ops("rollback_failed", "bosch_rollback", "모델 창고 champion과 API /model을 손으로 확인",
                      error=str(context.get("exception"))[:300], run_id=context["run_id"])


@dag(dag_id="bosch_rollback", schedule=None, catchup=False, tags=["bosch", "A5"],
     params={"reason": Param("운영 이상", type="string"), "sample": Param(None, type=["null", "object"])},
     default_args={"retries": 0, "on_failure_callback": rollback_failed})
def bosch_rollback():
    @task
    def do_rollback():
        p = get_current_context()["params"]
        res = ops_tasks.rollback(sample=p.get("sample"))
        alerts.notify_ops("rollback_done", "bosch_rollback", "되돌린 버전으로 운영 중. 원인 조사",
                          from_version=res["from"], to_version=res["to"], reason=p["reason"])
        return res

    do_rollback()


dag_obj = bosch_rollback()

if __name__ == "__main__":
    dag_obj.test()
