"""Загрузка модели и предсказание категории обращения.

Версия модели выбирается через переменную окружения MODEL_VERSION
(значения: baseline-v1 / candidate-v2) — так реализован откат к предыдущей версии.
"""
from __future__ import annotations

import joblib
import numpy as np

from .config import settings

VERSION_TO_PATH = {
    "baseline-v1": settings.MODEL_BASELINE_PATH,
    "candidate-v2": settings.MODEL_CANDIDATE_PATH,
}

# Метаданные версий (источник — MLflow run, см. паспорт проекта)
MODEL_REGISTRY = {
    "baseline-v1": {
        "model_file": "baseline_v1.joblib",
        "description": "TF-IDF (char 2-4) + LogisticRegression, C=1.0",
        "features": "char n-grams 2-4",
        "run_alias": "baseline",
    },
    "candidate-v2": {
        "model_file": "candidate_v2.joblib",
        "description": "TF-IDF (word 1-2 + char 2-5) + LogisticRegression, C=4.0, class_weight=balanced",
        "features": "word 1-2 + char 2-5",
        "run_alias": "candidate",
    },
}


def get_model_path(version: str) -> str:
    if version not in VERSION_TO_PATH:
        raise ValueError(f"Unknown model version: {version}")
    return VERSION_TO_PATH[version]


def load_model(version: str | None = None):
    """Загрузить joblib-пайплайн модели указанной версии."""
    v = version or settings.MODEL_VERSION
    return joblib.load(get_model_path(v))


def predict(text: str, version: str | None = None) -> dict:
    """Инференс: текст -> категория, уверенность, версия.

    Возвращает dict: {category, confidence, probabilities, version}.
    """
    v = version or settings.MODEL_VERSION
    model = load_model(v)
    probas = model.predict_proba([text])[0]
    classes = list(model.classes_)
    idx = int(np.argmax(probas))
    return {
        "category": classes[idx],
        "confidence": float(round(probas[idx], 4)),
        "probabilities": {
            c: float(round(p, 4)) for c, p in sorted(zip(classes, probas), key=lambda x: -x[1])
        },
        "version": v,
    }
