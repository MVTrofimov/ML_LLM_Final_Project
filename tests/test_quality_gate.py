"""Тесты quality gate: passed на хорошем отчёте, blocked на деградировавшем."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.quality_gate import validate  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "artifacts" / "reports"
REPORT_FILE = REPORTS / "eval_report.json"


@pytest.fixture()
def good_report():
    original = REPORT_FILE.read_text(encoding="utf-8")
    yield json.loads(original)
    REPORT_FILE.write_text(original, encoding="utf-8")


def _write(report: dict) -> None:
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")


def test_gate_passes_on_good_report(good_report):
    v = validate()
    assert v["status"] == "passed"


def test_gate_blocks_degraded_model(good_report):
    # Имитируем деградацию: accuracy ниже порога
    good_report["results"]["candidate-v2"]["accuracy"] = 0.55
    good_report["chosen"] = "candidate-v2"
    _write(good_report)
    v = validate()
    assert v["status"] == "failed"
    assert v["accuracy"] < v["threshold"]


def test_gate_blocks_when_low_confidence_rule_fails(good_report):
    # Мусор распознаётся слишком уверенно -> gate блокирует
    good_report["results"]["candidate-v2"]["low_confidence_rate_invalid"] = 0.0
    good_report["chosen"] = "candidate-v2"
    _write(good_report)
    v = validate()
    assert v["status"] == "failed"
    assert v["low_confidence_ok"] is False
