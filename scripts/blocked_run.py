"""Блокировка quality gate: поднимает порог до недостижимого и запускает DAG.

Демонстрирует: validate_gate -> failed, publish_release не выполняется.
Запуск: docker exec ... python scripts/blocked_run.py  (или локально с изменённым порогом)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/srv/app") if Path("/srv/app").is_dir() else Path(__file__).resolve().parents[1]

# 1. Поднимаем порог в evaluate (пишет threshold в отчёт) и в quality_gate —
#    имитация ужесточения требований. Порог берётся из отчёта, поэтому меняем оба.
THRESHOLD_OLD = "THRESHOLD = 0.80"
THRESHOLD_NEW = "THRESHOLD = 0.99"
patched_files = []
for rel in ("pipeline/evaluate.py", "pipeline/quality_gate.py"):
    f = ROOT / rel
    src = f.read_text(encoding="utf-8")
    if THRESHOLD_OLD in src:
        f.write_text(src.replace(THRESHOLD_OLD, THRESHOLD_NEW), encoding="utf-8")
        patched_files.append(rel)
print("[blocked_run] THRESHOLD -> 0.99 in", patched_files)

# 2. Полный DAG-прогон: evaluate пересчитает метрики, validate упадёт, publish не выполнится
env = (
    "export AIRFLOW_HOME=/srv/app/airflow_home && "
    "export PATH=/home/appuser/.local/bin:/usr/local/bin:/usr/bin:/bin && "
)
r = subprocess.run(
    ["airflow", "dags", "test", "ticket_router_pipeline", "2026-12-23"],
    cwd=str(ROOT), env={"PATH": "/home/appuser/.local/bin:/usr/local/bin:/usr/bin:/bin",
                        "AIRFLOW_HOME": "/srv/app/airflow_home"},
    capture_output=True, text=True,
)
out = r.stdout + r.stderr
# Ключевые строки
for line in out.splitlines():
    if any(k in line for k in ["new_state=success", "new_state=failed", "Marking", "DagRun Finished", "QUALITY GATE", "up_for_retry"]):
        print(line[:200])

# 3. Восстанавливаем порог во всех изменённых файлах
for rel in patched_files:
    f = ROOT / rel
    f.write_text(f.read_text(encoding="utf-8").replace(THRESHOLD_NEW, THRESHOLD_OLD), encoding="utf-8")
print("[blocked_run] THRESHOLD restored -> 0.80")
sys.exit(0)
