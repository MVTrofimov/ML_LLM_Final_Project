"""FastAPI сервис маршрутизации обращений.

Маршруты:
- POST /predict  — категория + уверенность + версия модели
- GET  /health   — живость сервиса
- GET  /version  — версия сервиса и модели
- GET  /metrics  — сводка по логам (latency, ошибки)
"""
from __future__ import annotations

import json
from collections import deque

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from . import model as model_module
from .config import settings
from .logging_utils import Timer, log_prediction, new_request_id

app = FastAPI(
    title="Ticket Router API",
    description="Маршрутизация обращений в поддержку: текст -> категория + уверенность",
    version=settings.APP_VERSION,
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=settings.MAX_TEXT_LEN)

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text must not be blank or whitespace only")
        return v


class PredictResponse(BaseModel):
    request_id: str
    category: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str
    low_confidence: bool


class ErrorResponse(BaseModel):
    detail: str


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    request_id = new_request_id()
    timer = Timer()
    try:
        result = model_module.predict(req.text)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not found. Run: python -m pipeline.steps all",
        )
    except Exception as e:  # контролируемый ответ вместо traceback
        raise HTTPException(status_code=500, detail=f"Inference error: {type(e).__name__}")

    latency = timer.ms()
    entry = log_prediction(
        request_id=request_id,
        text=req.text,
        result=result,
        status="ok",
        latency_ms=latency,
    )

    return PredictResponse(
        request_id=request_id,
        category=result["category"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        model_version=result["version"],
        low_confidence=result["confidence"] < 0.5,
    )


@app.get("/health")
def health():
    return {"status": "ok", "app": settings.APP_NAME, "env": settings.ENVIRONMENT}


@app.get("/version")
def version():
    return {
        "app_version": settings.APP_VERSION,
        "model_version": settings.MODEL_VERSION,
        "model_alias": model_module.MODEL_REGISTRY.get(settings.MODEL_VERSION, {}).get(
            "run_alias"
        ),
        "environment": settings.ENVIRONMENT,
    }


@app.get("/metrics")
def metrics():
    """Сводка по последним запросам из лога (для демонстрации мониторинга)."""
    log_file = settings.LOG_PATH
    latencies: deque[float] = deque(maxlen=500)
    n_total = 0
    n_error = 0
    versions: dict[str, int] = {}
    try:
        with open(log_file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                n_total += 1
                versions[e.get("model_version") or "unknown"] = (
                    versions.get(e.get("model_version") or "unknown", 0) + 1
                )
                if e.get("status") != "ok":
                    n_error += 1
                latencies.append(float(e.get("latency_ms") or 0))
    except FileNotFoundError:
        return {"requests": 0, "note": "no requests logged yet"}

    lat = list(latencies)
    return {
        "requests_total": n_total,
        "requests_errors": n_error,
        "error_rate": round(n_error / n_total, 4) if n_total else 0.0,
        "latency_ms_avg_last500": round(float(np.mean(lat)), 2) if lat else None,
        "latency_ms_p95_last500": round(float(np.percentile(lat, 95)), 2) if lat else None,
        "by_model_version": versions,
    }
