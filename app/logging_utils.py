"""Структурированные логи запросов (request_id, версия, статус, время)."""
from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .config import settings

logger = logging.getLogger(settings.APP_NAME)


def _setup_logger() -> logging.Logger:
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def _truncate(text: str, limit: int) -> str:
    return text[:limit]


def log_prediction(
    request_id: str,
    text: str,
    result: dict,
    status: str,
    latency_ms: float,
    error: str | None = None,
) -> dict:
    """Записать структурированный лог предсказания (stdout + jsonl-файл).

    В лог попадает только обрезанный текст (MAX_LOG_TEXT_LEN) — PII-минимизация.
    """
    log = _setup_logger()
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "model_version": result.get("version"),
        "category": result.get("category"),
        "confidence": result.get("confidence"),
        "status": status,
        "latency_ms": round(latency_ms, 2),
        "input_len": len(text),
        "input_preview": _truncate(text, settings.MAX_LOG_TEXT_LEN),
        "error": error,
    }
    log.info(
        "request_id=%s version=%s status=%s category=%s confidence=%s latency_ms=%s",
        entry["request_id"],
        entry["model_version"],
        entry["status"],
        entry["category"],
        entry["confidence"],
        entry["latency_ms"],
    )
    if settings.LOG_REQUESTS_TO_FILE:
        p = Path(settings.LOG_PATH)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


class Timer:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    def ms(self) -> float:
        return (time.perf_counter() - self.start) * 1000
