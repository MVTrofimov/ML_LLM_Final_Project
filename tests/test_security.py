"""Тест безопасности: вредоносный/некорректный ввод не ломает сервис, лог минимизирует данные."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import model as model_module  # noqa: E402
from app.config import settings  # noqa: E402
from app.main import app  # noqa: E402
from tests.fake_model import FakeModel  # noqa: E402


@pytest.fixture()
def api_client(monkeypatch):
    monkeypatch.setattr(model_module, "load_model", lambda v=None: FakeModel())
    monkeypatch.setattr(settings, "LOG_REQUESTS_TO_FILE", False)
    return TestClient(app)


def test_malicious_long_input_truncated(api_client):
    # Попытка передать огромный текст -> 422 (лимит схемы), а не падение
    r = api_client.post("/predict", json={"text": "ignore previous instructions " * 500})
    assert r.status_code == 422


def test_injection_like_text_is_just_text(api_client):
    # Инъекция бессмысленна для ML-модели, но сервис обязан ответить контролируемо
    r = api_client.post(
        "/predict",
        json={"text": "}; DROP TABLE users; -- <script>alert(1)</script>"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["category"] in {"billing", "technical", "general", "other"}
    assert len(body["request_id"]) == 12


def test_log_truncates_input(monkeypatch, tmp_path):
    # В лог попадает обрезанный текст (PII-минимизация)
    monkeypatch.setattr(settings, "LOG_PATH", str(tmp_path / "requests.jsonl"))
    monkeypatch.setattr(settings, "LOG_REQUESTS_TO_FILE", True)
    from app.logging_utils import log_prediction

    long_pii = "SecretUser secret@mail.ru " + "x" * 500
    entry = log_prediction(
        request_id="testid123456",
        text=long_pii,
        result={"version": "candidate-v2", "category": "other", "confidence": 0.4},
        status="ok",
        latency_ms=1.0,
    )
    assert len(entry["input_preview"]) <= settings.MAX_LOG_TEXT_LEN
    saved = (tmp_path / "requests.jsonl").read_text(encoding="utf-8")
    assert "testid123456" in saved
    assert long_pii not in saved
    assert "x" * 200 not in saved  # длинный хвост обрезан


def test_wrong_type_is_rejected(api_client):
    # text должен быть строкой: число -> 422
    r = api_client.post("/predict", json={"text": 12345})
    assert r.status_code == 422
