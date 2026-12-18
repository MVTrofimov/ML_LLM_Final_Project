"""Тесты API: health, version, успешный predict, некорректный ввод, откат версии.

Модель подменяется заглушкой (никаких больших весов и сети) — требование задания.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import model as model_module
from app.config import settings
from app.main import app
from tests.fake_model import FakeModel


@pytest.fixture()
def api_client(monkeypatch):
    monkeypatch.setattr(model_module, "load_model", lambda v=None: FakeModel())
    monkeypatch.setattr(settings, "LOG_REQUESTS_TO_FILE", False)
    return TestClient(app)


def test_health(api_client):
    r = api_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"


def test_version(api_client):
    r = api_client.get("/version")
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == settings.MODEL_VERSION


def test_predict_ok(api_client):
    r = api_client.post("/predict", json={"text": "I was charged twice, refund please"})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] == "billing"
    assert body["model_version"] == settings.MODEL_VERSION
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["request_id"]


def test_predict_invalid_blank(api_client):
    # Пустой текст -> 422, модель не вызывается
    r = api_client.post("/predict", json={"text": "   "})
    assert r.status_code == 422


def test_predict_invalid_missing_field(api_client):
    r = api_client.post("/predict", json={})
    assert r.status_code == 422


def test_predict_too_long(api_client):
    r = api_client.post("/predict", json={"text": "a" * 2000})
    assert r.status_code == 422


def test_rule_low_confidence_flag(api_client):
    # Неуверенный прогноз -> low_confidence=true (равные вероятности 0.25)
    r = api_client.post("/predict", json={"text": "zzz qqq xxx"})
    body = r.json()
    assert body["low_confidence"] is True
    assert body["confidence"] == 0.25
    assert body["category"] in {"billing", "technical", "general", "other"}


def test_rollback_to_baseline(api_client, monkeypatch):
    # Откат: MODEL_VERSION=baseline-v1 должен работать через ту же функцию predict
    monkeypatch.setattr(settings, "MODEL_VERSION", "baseline-v1")
    result = model_module.predict("I was charged twice, refund please", version="baseline-v1")
    assert result["version"] == "baseline-v1"


def test_unknown_version_rejected():
    with pytest.raises(ValueError):
        model_module.predict("test", version="no-such-version")
