"""MLflow helpers: эксперимент, git commit, контекстный менеджер run."""
from __future__ import annotations

import subprocess
from contextlib import contextmanager

from app.config import settings


def get_git_commit() -> str | None:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=settings_root())
            .decode()
            .strip()
        )
    except Exception:
        return None


def settings_root() -> str:
    from pathlib import Path

    return str(Path(__file__).resolve().parents[1])


@contextmanager
def mlflow_run(enabled: bool = True, run_name: str = "pipeline-evaluate"):
    """Контекстный менеджер: даёт (mlflow, run_ids-dict). Не падает без MLflow."""
    run_ids: dict = {}
    if not enabled:
        yield None, run_ids
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
        with mlflow.start_run(run_name=run_name):
            yield mlflow, run_ids
    except Exception as e:  # MLflow не блокирует pipeline (но в отчёт попадёт note)
        print(f"[mlflow] disabled: {type(e).__name__}: {e}")
        yield None, run_ids
