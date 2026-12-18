"""Показ истории DagRun из airflow.db."""
import sqlite3

conn = sqlite3.connect("/srv/app/airflow_home/airflow.db")
print("dag_id | run_id | state")
for row in conn.execute(
    "SELECT dag_id, run_id, state FROM dag_run ORDER BY id DESC LIMIT 6"
):
    print(" | ".join(row))
