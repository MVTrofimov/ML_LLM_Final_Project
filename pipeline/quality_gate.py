"""Step 3: validate — quality gate по главной метрике.

Gate возвращает статус passed/failed по порогу accuracy >= 0.80 (см. eval/EVAL_README.md).
Выход publish появляется только после успешного валидации.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "artifacts" / "reports"


def validate(min_accuracy: float | None = None) -> dict:
    report = json.loads((REPORTS / "eval_report.json").read_text(encoding="utf-8"))
    threshold = min_accuracy if min_accuracy is not None else report["threshold"]
    chosen = report["chosen"]
    acc = report["results"][chosen]["accuracy"]

    # Требование к invalid-случаям: минимум половина распознаётся с низкой уверенностью
    lc = report["results"][chosen]["low_confidence_rate_invalid"]
    lc_ok = lc is not None and lc >= 0.5

    passed = acc >= threshold and lc_ok
    verdict = {
        "gate": "quality_gate",
        "status": "passed" if passed else "failed",
        "chosen_version": chosen,
        "accuracy": acc,
        "threshold": threshold,
        "low_confidence_rate_invalid": lc,
        "low_confidence_ok": lc_ok,
    }
    (REPORTS / "gate_result.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    return verdict


if __name__ == "__main__":
    v = validate()
    sys.exit(0 if v["status"] == "passed" else 1)
