"""Общая конфигурация проекта.

Все настройки читаются из переменных окружения (файл .env, см. .env.example).
"""
from pathlib import Path

from pydantic_settings import BaseSettings

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    # Service
    APP_NAME: str = "ticket-router"
    APP_VERSION: str = "1.0.0"
    MODEL_VERSION: str = "candidate-v2"  # baseline-v1 | candidate-v2
    ENVIRONMENT: str = "dev"

    # Paths
    MODEL_BASELINE_PATH: str = str(ROOT / "artifacts" / "models" / "baseline_v1.joblib")
    MODEL_CANDIDATE_PATH: str = str(ROOT / "artifacts" / "models" / "candidate_v2.joblib")
    LOG_PATH: str = str(ROOT / "artifacts" / "logs" / "requests.jsonl")
    PREDICTION_LOG: str = str(ROOT / "artifacts" / "logs" / "predictions.jsonl")

    # Limits / safety
    MAX_TEXT_LEN: int = 1000
    MAX_LOG_TEXT_LEN: int = 120  # обрезаем текст в логах (PII-минимизация)

    # Request logging to file
    LOG_REQUESTS_TO_FILE: bool = True

    # Airflow/MLflow
    MLFLOW_TRACKING_URI: str = "sqlite:///mlflow.db"
    MLFLOW_EXPERIMENT_NAME: str = "ticket-router"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
