"""Единая точка входа pipeline: prepare -> evaluate -> validate -> publish.

Запуск: python -m pipeline.steps all   (или отдельный шаг: prepare / evaluate / validate / publish)
Повторный запуск с теми же входами безопасен: шаги перезаписывают артефакты
детерминированно (seed=42), publish выполняется только после passed gate.
"""
from __future__ import annotations

import json
import sys

from .prepare import prepare
from .evaluate import evaluate
from .quality_gate import validate
from .publish import publish


def main(argv: list[str]) -> int:
    step = argv[1] if len(argv) > 1 else "all"

    if step in ("prepare", "all"):
        info = prepare()
        print(f"[prepare] eval {info['version']}: {info['n_cases']} cases, sha={info['sha256_16']}")
        if step == "prepare":
            return 0

    if step in ("evaluate", "all"):
        report = evaluate()
        print(f"[evaluate] baseline acc={report['results']['baseline-v1']['accuracy']} "
              f"candidate acc={report['results']['candidate-v2']['accuracy']}")
        if step == "evaluate":
            return 0

    if step in ("validate", "all"):
        verdict = validate()
        if verdict["status"] != "passed":
            print("[validate] QUALITY GATE FAILED — publish blocked")
            return 1
        if step == "validate":
            return 0

    if step in ("publish", "all"):
        release = publish()
        print(f"[publish] released {release['released_version']} "
              f"(accuracy={release['accuracy']}, run_id={release['run_id']})")
        return 0

    print(f"Unknown step: {step}. Use: prepare|evaluate|validate|publish|all")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
