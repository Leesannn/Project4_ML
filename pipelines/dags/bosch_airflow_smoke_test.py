import logging

from airflow.sdk import dag, task


@dag(
    dag_id="bosch_airflow_smoke_test",
    description="Verify that local Airflow can run two dependent tasks.",
    schedule=None,
    catchup=False,
    tags=["bosch", "local"],
)
def bosch_airflow_smoke_test():
    @task
    def prepare_message() -> str:
        return "Bosch Airflow smoke test"

    @task
    def confirm_message(message: str) -> None:
        logging.getLogger(__name__).info("Received from upstream task %s", message)

    confirm_message(prepare_message())


smoke_test = bosch_airflow_smoke_test()
