"""Airflow DAG (Airflow 3.x): prepare -> evaluate -> validate (quality gate) -> publish.

Запуск из корня проекта:
  airflow dags trigger ticket_router_pipeline
или разовый прогон без scheduler:
  airflow dags test ticket_router_pipeline <logical_date>

Расписание ручное (schedule=None) — допустимо по заданию. Задача validate_gate
может завершиться ошибкой (exit code 1) при провале quality gate — это
демонстрация заблокированного запуска; downstream publish не выполнится.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow.providers.standard.operators.python import PythonOperator

def _find_project_root() -> str:
    """Найти корень проекта (каталог с pipeline/steps.py): env -> вверх от файла DAG -> cwd."""
    import os

    root = os.environ.get("PROJECT_ROOT")
    if root and os.path.isfile(os.path.join(root, "pipeline", "steps.py")):
        return root
    # В контейнере DAG копируется в <root>/airflow_home/dags/, локально лежит в <root>/dags/
    candidates = [
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),  # parent of dags/
        os.getcwd(),
    ]
    for c in candidates:
        if os.path.isfile(os.path.join(c, "pipeline", "steps.py")):
            return c
    return os.getcwd()


PROJECT_ROOT = _find_project_root()


def _run_step(step: str, **_) -> None:
    import subprocess
    import sys

    r = subprocess.run(
        [sys.executable, "-m", "pipeline.steps", step],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    print(r.stdout[-4000:])
    if r.returncode != 0:
        print(r.stderr[-4000:])
        raise RuntimeError(f"pipeline step '{step}' failed with exit code {r.returncode}")


default_args = {
    "owner": "ml-team",
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

from airflow.sdk import DAG  # Airflow 3.x

with DAG(
    dag_id="ticket_router_pipeline",
    description="Полный цикл: prepare -> evaluate -> validate -> publish",
    default_args=default_args,
    schedule=None,  # ручной запуск
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["ml", "ticket-router", "lifecycle"],
) as dag:
    prepare = PythonOperator(
        task_id="prepare_data",
        python_callable=_run_step,
        op_kwargs={"step": "prepare"},
    )

    evaluate = PythonOperator(
        task_id="evaluate_models",
        python_callable=_run_step,
        op_kwargs={"step": "evaluate"},
    )

    validate_gate = PythonOperator(
        task_id="validate_gate",
        python_callable=_run_step,
        op_kwargs={"step": "validate"},
    )

    publish = PythonOperator(
        task_id="publish_release",
        python_callable=_run_step,
        op_kwargs={"step": "publish"},
    )

    prepare >> evaluate >> validate_gate >> publish
