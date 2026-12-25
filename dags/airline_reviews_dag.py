"""Weekly run: fetch new reviews, rebuild the clean table, then build and test the dbt marts.

Unrun: Airflow is not installed in this project. Set the Airflow variable airline_home to the repo path on the
worker; `python` needs this package installed and `dbt` needs dbt-duckdb (see pyproject.toml).
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

STEPS = {
    "scrape": "python -m airline_reviews.scrape_reviews --incremental",
    "pipeline": "python -m airline_reviews.pipeline",
    "dbt_build": "dbt build --project-dir dbt --profiles-dir dbt",
}

with DAG("airline_reviews_weekly", start_date=datetime(2026, 1, 1), schedule="@weekly", catchup=False,
         default_args={"retries": 2, "retry_delay": timedelta(minutes=10)}) as dag:
    tasks = [BashOperator(task_id=name, bash_command=command, cwd="{{ var.value.get('airline_home', '.') }}")
             for name, command in STEPS.items()]
    tasks[0] >> tasks[1] >> tasks[2]
