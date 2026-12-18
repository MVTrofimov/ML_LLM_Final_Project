# Паспорт проекта — Ticket Router

## 1. Задача и пользователь

- **Задача:** маршрутизация обращений в поддержку: текст заявки → категория (`billing` / `technical` / `general` / `other`) + уверенность. Ожидание поведения на невалидном вводе — низкая уверенность (флаг `low_confidence`).
- **Пользователь:** оператор поддержки, сортирующий входящие заявки.
- **Вариант:** **В — небольшая ML-модель** (scikit-learn, CPU, локально, бесплатно).
- **Версия проекта:** 1.0.0 (сервис), модели: `baseline-v1`, `candidate-v2`.

## 2. Репозиторий и версии

| Компонент | Версия / идентификатор |
|---|---|
| Репозиторий | локальный git-репозиторий проекта (ссылка/доступ согласовываются с преподавателем) |
| Git commit | фиксируется при сдаче; команда `git rev-parse HEAD` в корне проекта |
| Python | 3.13.5 (локально), 3.12 (Docker/CI) |
| Основные библиотеки | scikit-learn 1.9.1, pandas 2.2.3, numpy 2.1.3, mlflow 3.18.2, fastapi 0.168.2, pydantic 2.10.3 (полный список — `requirements.txt`) |
| Данные обучения | `data/raw/tickets.csv` → `data/processed/train.csv`, 80 синтетических обращений, 4 класса |
| Eval-набор | **v1**, 24 случая (14 normal, 4 borderline, 6 invalid), sha256-16: `80ef2bfe616d91c8` (тег `eval_sha256_16` в каждом MLflow run; файл — `data/processed/eval.jsonl` в Git и в артефактах runs) |
| Seed | 42 (LogReg random_state, везде одинаковый) |
| Модель baseline-v1 | TF-IDF char_wb 2–4 + LogisticRegression(C=1.0) — `artifacts/models/baseline_v1.joblib` |
| Модель candidate-v2 | TF-IDF word 1–2 + char_wb 2–5 (FeatureUnion) + LogisticRegression(C=4.0, balanced) — `artifacts/models/candidate_v2.joblib` |
| Признаки/preprocessing | версии векторизаторов и гиперпараметры логируются как MLflow params (`vectorizer`, `C`, `class_weight`, `seed`) — для ML-варианта это аналог версии промпта |

## 3. Метрика, порог, результаты

- **Главная метрика:** accuracy на 14 normal-случаях eval-набора. **Порог выпуска: 0.80** (зафиксирован до финального сравнения в `eval/EVAL_README.md` и `pipeline/quality_gate.py`; обоснование: random ~0.25, учебная задача, 0.80 достижимо и осмысленно).
- Дополнительное правило gate: `low_confidence_rate_invalid >= 0.5` (минимум половина мусорных вводов распознаётся с уверенностью < 0.5).
- **Baseline-v1:** accuracy **0.8889**, macro-F1 0.8786, low_conf_rate 1.0, avg inference 0.61 мс.
- **Candidate-v2:** accuracy **0.8889**, macro-F1 0.8786, low_conf_rate 1.0, avg inference 1.31 мс, **avg confidence on correct 0.73 против 0.41 у baseline** — лучшая калибровка уверенности; поэтому candidate-v2 выбран выпускаемой версией (правило выбора в `pipeline/evaluate.py`).
- **Два разобранных ошибочных случая** (обе версии, `artifacts/reports/errors_analysis.md`):
  1. `t122` «Kak vernut dengi, esli servis ne rabotal tri dnya?» — ожидалось `billing`, получено `general` (conf 0.43). Причина: текст про «сервис не работал» технической лексикой перекрывает платёжную тему; в обучении мало примеров пересечения «деньги + простой сервиса». Возможное улучшение: добавить примеры компенсаций за простой.
  2. `t124` «Skolko stoit podpiska i est li skidka dlya studentov?» — ожидалось `billing`, получено `other` (conf 0.34). Причина: вопрос о цене без слов оплаты/счёта лексически ближе к «общим вопросам»; в train цена представлена только в связке с оплатой. Возможное улучшение: расширить train примерами «сколько стоит», «тариф», «скидка».
- Оба случая — пограничные (case_type=borderline), их поведение обсуждается в отчёте; обе версии ошибаются одинаково, что отражает пределы учебного корпуса.

## 4. MLflow

- Tracking URI: `sqlite:///mlflow.db`, эксперимент **`ticket-router`**.
- **Run baseline-v1:** см. отчёт `artifacts/reports/eval_report.json` → `run_ids` (актуальные после перезапуска evaluate с финальным коммитом репозитория).
- **Run candidate-v2:** см. отчёт `artifacts/reports/eval_report.json` → `run_ids`.
- **Registry:** модель `ticket-router-model`, последняя версия с alias **`champion`** → source `runs:/<run_id выбранной версии>/model` (привязка версии к run; точные ID — в `artifacts/models/current_release.json`).
- **Связанный с запросом лог:** `artifacts/logs/requests.jsonl` — структура: ts, request_id, model_version, category, confidence, status, latency_ms, input_len, input_preview. Пример строк сохранён в `artifacts/reports/sample_request_log.jsonl` (3 записи, в т.ч. мусорный ввод `!!!???` с confidence 0.29). (LLM-trace заменён структурированным логом с версией и результатом — соответствует ML-варианту по разделу 9 задания.)
- Run ID выпущенной версии записан в `artifacts/models/current_release.json` (`run_id`) и в `artifacts/reports/eval_report.json` (`run_ids`).

## 5. Pipeline и Airflow

- **Шаги:** `prepare` → `evaluate` → `validate` (quality gate) → `publish`; единая точка входа `python -m pipeline.steps all`. Входы/выходы каждого шага описаны в docstring модуля; шаги запускаются командой без ручного изменения исходников.
- **Gate:** `pipeline/quality_gate.py` возвращает статус passed/failed (accuracy ≥ 0.80 и low_confidence_rule) и пишет `artifacts/reports/gate_result.json`; `publish` читает gate-файл и **блокируется**, если статус не passed (SystemExit).
- **DAG:** `ticket_router_pipeline` (`dags/ticket_router_dag.py`, Airflow 3.x, PythonOperator → `pipeline.steps`), задачи `prepare_data >> evaluate_models >> validate_gate >> publish_release`, schedule=None (ручной), retries=1. **Airflow выполнен в Docker-контейнере сервиса** (Airflow 3.x не поддерживает Windows нативно — `fcntl`/`SIGALRM`); команды в README раздел 10, способ 2.
- **Успешный запуск:** `airflow dags test ticket_router_pipeline 2026-12-20` — все 4 задачи success, DagRun `manual__2026-12-18T16:46:20...` state=success (проверено в контейнере, история: `scripts/show_dag_runs.py`).
- **Заблокированный запуск + retry:** скрипт `scripts/blocked_run.py` временно поднимает порог gate до 0.99 (недостижимо) и повторяет DAG-прогон: `validate_gate` → **failed** (2 попытки: `try_number=2` — retry сработал, `retries=1`), `publish_release` → **upstream_failed** (не выполнен из-за зависимости `>>`), DagRun state=failed. Порог возвращается к 0.80 автоматически. Вывод `scripts/show_dag_runs.py` (реальная история):
  ```
  ticket_router_pipeline | manual__...16:50:33... | failed   <- заблокированный прогон
  ticket_router_pipeline | manual__...16:49:49... | success
  ticket_router_pipeline | manual__...16:46:20... | success  <- успешный прогон
  ```
  Задачи заблокированного прогона: `evaluate_models | success | 1`, `prepare_data | success | 1`, `publish_release | upstream_failed | 0`, `validate_gate | failed | 2`.
- **Повторный запуск:** повтор `airflow dags test` с той же/новой датой перезапускает шаги; артефакты детерминированы (seed=42), файлы перезаписываются эквивалентным содержимым, история фиксируется новыми run в MLflow (проверено: 4 успешных прогона подряд не ломают pipeline; pipeline самовосстанавливается после испорченного eval_report, пересчитывая evaluate).

## 6. Сервис, контейнер, тесты, CI

- **Маршруты:** `POST /predict` (текст → категория, confidence, probabilities, model_version, low_confidence, request_id), `GET /health`, `GET /version`, `GET /metrics`.
- **Обработка ошибок:** пустой/пробельный ввод, >1000 символов, не-строка → 422 (модель не вызывается); отсутствующий артефакт → 503 с подсказкой команды; прочие ошибки инференса → контролируемый 500 без traceback пользователю.
- **Конфигурация:** из переменных окружения (`app/config.py`, pydantic-settings), `.env.example` без секретов, `.env` в `.gitignore`.
- **Docker:** образ `ticket-router:latest` (Dockerfile, python:3.12-slim, non-root user, HEALTHCHECK, image id `d4b6d15e0cc1`). Smoke-test выполнен: контейнер `ticket-router-api` на порту 8001 — `GET /health` = `{"status":"ok"}`, `GET /version` = `model_version: candidate-v2`, `POST /predict` на 9 запросах (8 корректных категорий + 1 мусорный с confidence 0.29 + пустой → 422), `GET /metrics` показал `requests_total: 10, error_rate: 0`. Откат проверен в контейнере: `MODEL_VERSION=baseline-v1` → `/version` показывает baseline-v1, predict работает. Демо-скрипт: `python scripts/demo_requests.py http://localhost:8001`.
- **Тесты:** 16 passed (`pytest tests -q`): health, version, успешный predict, 4 варианта некорректного ввода, low_confidence-правило, откат версии, неизвестная версия, gate passed/2 варианта failed, вредоносный ввод, обрезка лога. Модель подменяется `tests/fake_model.py`.
- **CI:** `.github/workflows/ci.yml` — pytest + полный pipeline с gate + publish (только при passed) + выгрузка отчётов-артефактов; без API-ключей, GPU и больших загрузок.

## 7. Эксплуатация, откат, ресурсы, безопасность

- **Метрики эксплуатации:** `artifacts/logs/requests.jsonl` + `GET /metrics` (requests_total, error_rate, avg/p95 latency, распределение по версиям). Реальная демонстрация: 10 запросов через `scripts/demo_requests.py` → `/metrics`: `requests_total: 10, error_rate: 0.0, avg latency 225 мс (первый запрос ~1.8 с — загрузка модели), p95 1137 мс, by_model_version: {candidate-v2: 10}`.
- **Реакция на сбой и порог:** error_rate > 15% за день или недельная accuracy по обратной связи операторов < 0.75 → разбор; решающее правило отката — `MODEL_VERSION=baseline-v1` и рестарт сервиса, затем smoke-test `/version` + `/predict` (раздел 6 README). Истинные метки собираются пометками операторов (CSV, еженедельно).
- **Ресурсы/стоимость:** инференс 0.6–1.3 мс на CPU, модель < 5 МБ RAM, обучение ~0.2 с; подписка/платный API не требуются (стоимость 0), бюджеты — только локальное время CPU.
- **Безопасность:** лимит ввода 1000 символов; в логах текст обрезан до 120 символов (PII-минимизация), логируются только категория/уверенность/версия/latency; тест рисков — SQL/script-инъекция и переполнение ввода (`tests/test_security.py`); персональные данные в проекте отсутствуют (данные синтетические); настоящих ключей нет ни в коде, ни в логах, ни в паспорте.
- **Откат к предыдущей версии:** поменять `MODEL_VERSION` (env) или тег образа (`-e MODEL_VERSION=baseline-v1`), рестарт, smoke-test. Обе версии артефактов всегда лежат в `artifacts/models/`.

## 8. Проверка преподавателем (быстрый маршрут)

```bash
pip install -r requirements.txt
python -m pipeline.steps all      # pipeline + MLflow + gate + publish
pytest tests -q                   # 16 passed
uvicorn app.main:app --port 8000  # сервис
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"text\":\"Oplata proshla, no podpiska ne aktivirovalas\"}"
mlflow ui --backend-store-uri sqlite:///mlflow.db   # experiment ticket-router, 2 runs, Registry
docker build -t ticket-router:latest . && docker run -p 8000:8000 ticket-router:latest
```
