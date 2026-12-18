"""Step 4: publish — фиксация выбранной версии после успешного quality gate.

Публикация = запись current_release.json (единственный источник истины для сервиса)
+ регистрация версии модели в MLflow Registry (stage/alias).
Повторный запуск с теми же входами не портит артефакты: файл перезаписывается
тем же содержимым, а в MLflow создаётся новый run с явной связью с версией.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .mlflow_utils import get_git_commit, mlflow_run

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "artifacts" / "reports"


def publish() -> dict:
    gate = json.loads((REPORTS / "gate_result.json").read_text(encoding="utf-8"))
    if gate["status"] != "passed":
        raise SystemExit(
            "publish BLOCKED: quality gate did not pass. "
            "Fix the model or eval first (pipeline/steps.py evaluate)."
        )

    report = json.loads((REPORTS / "eval_report.json").read_text(encoding="utf-8"))
    chosen = report["chosen"]
    release = {
        "released_version": chosen,
        "model_file": f"{'baseline_v1' if chosen == 'baseline-v1' else 'candidate_v2'}.joblib",
        "run_id": report["run_ids"].get(chosen),
        "accuracy": report["results"][chosen]["accuracy"],
        "threshold": report["threshold"],
        "gate_status": gate["status"],
        "git_commit": get_git_commit() or "n/a",
        "released_at": datetime.now(timezone.utc).isoformat(),
    }
    out = ROOT / "artifacts" / "models" / "current_release.json"
    out.write_text(json.dumps(release, ensure_ascii=False, indent=2), encoding="utf-8")

    # Registry: привязка версии модели к run (алиас champion -> выбранная версия)
    with mlflow_run(enabled=True, run_name="pipeline-publish") as (mlflow, _):
        if mlflow is not None:
            try:
                from mlflow.tracking import MlflowClient

                client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
                exp = client.get_experiment_by_name("ticket-router")
                if exp is not None:
                    model_name = "ticket-router-model"
                    try:
                        client.create_registered_model(model_name)
                    except Exception:
                        pass  # уже существует
                    src = f"runs:/{release['run_id']}/model"
                    mv = client.create_model_version(
                        name=model_name, source=src, run_id=release["run_id"],
                        tags={"release_accuracy": str(release["accuracy"]), "gate": "passed"},
                    )
                    client.set_registered_model_alias(model_name, "champion", mv.version)
                    release["registry"] = {"name": model_name, "version": mv.version, "alias": "champion"}
                    out.write_text(json.dumps(release, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as e:
                print(f"[registry] skipped: {type(e).__name__}: {e}")

    print(json.dumps(release, ensure_ascii=False, indent=2))
    return release


if __name__ == "__main__":
    publish()
