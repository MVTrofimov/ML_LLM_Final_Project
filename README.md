# Ticket Router — итоговый проект по жизненному циклу ML/LLM моделей

**Задача:** маршрутизация обращений в поддержку. Вход — текст заявки (транслит/русский/английский), выход — категория (`billing`, `technical`, `general`, `other`), уверенность и краткое пояснение вероятностей.

**Пользователь:** дежурный оператор поддержки, который должен быстро направить обращение нужной команде.

**Путь реализации:** **В — небольшая ML-модель** (TF-IDF + LogisticRegression, обучение/инференс локально на CPU, без GPU, без платных API и ключей).

---

## 1. Архитектура

```
data/raw/*.csv ──► prepare ──► evaluate (baseline vs candidate, MLflow) ──► validate (quality gate) ──► publish (Registry)
                                                                                                              │
                                                                                                              ▼
                                    app/main.py (FastAPI: /predict, /health, /version, /metrics) ◄─ current_release.json
                                          │
                                          ▼
                                   artifacts/logs/requests.jsonl (request_id, версия, статус, latency)
```

- **baseline-v1** — TF-IDF (char_wb 2–4) + LogisticRegression(C=1.0)
- **candidate-v2** — TF-IDF (word 1–2 + char_wb 2–5, FeatureUnion) + LogisticRegression(C=4.0, balanced)

Обе версии сравниваются на **одном и том же** eval-наборе (`data/processed/eval.jsonl`, v1, 24 случая).

## 2. Требования

- Python 3.12+ (проверено на 3.13), Docker 24+ — опционально, для контейнера
- 2 ГБ RAM, CPU — достаточно; всё работает локально и бесплатно
- Windows/Linux/macOS

## 3. Установка

```bash
git clone <репозиторий>
cd ml-final-project-ticket-router
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env   # (Linux/macOS: cp .env.example .env)
```

## 4. Полный цикл (pipeline + MLflow)

```bash
# Все шаги: prepare -> evaluate -> validate -> publish
python -m pipeline.steps all

# Или по отдельности:
python -m pipeline.steps prepare     # нормализация данных, eval v1 + sha256
python -m pipeline.steps evaluate    # обучение и сравнение 2 версий, 2 MLflow runs
python -m pipeline.steps validate    # quality gate: accuracy >= 0.80 + low_confidence правило
python -m pipeline.steps publish     # выпуск chosen-версии + Registry alias champion
```

Артефакты: `artifacts/models/*.joblib`, `artifacts/models/current_release.json`, `artifacts/reports/eval_report.json`, `artifacts/reports/gate_result.json`, `artifacts/reports/errors_analysis.md`.

MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db` → http://localhost:5000 (эксперимент `ticket-router`, 2 runs с параметрами/метриками/тегами/артефактами + Registry-модель `ticket-router-model` с alias `champion`).

## 5. Сервис (FastAPI)

```bash
uvicorn app.main:app --reload --port 8000
```

Проверка:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/version
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d "{\"text\": \"I was charged twice, refund please\"}"
```

Пример ответа `/predict`:

```json
{
  "request_id": "a1b2c3d4e5f6",
  "category": "billing",
  "confidence": 0.7012,
  "probabilities": {"billing": 0.7012, "general": 0.12, "other": 0.1, "technical": 0.08},
  "model_version": "candidate-v2",
  "low_confidence": false
}
```

Ошибки: пустой/пробельный текст, длина > 1000, не-строка → **422** с понятным сообщением; отсутствие артефакта модели → **503**. Схема запроса/ответа — `/docs` (Swagger UI).

## 6. Откат к предыдущей версии

Версия модели задаётся переменной окружения `MODEL_VERSION`:

```bash
# Linux/macOS
MODEL_VERSION=baseline-v1 uvicorn app.main:app --port 8000
# Windows PowerShell
$env:MODEL_VERSION="baseline-v1"; uvicorn app.main:app --port 8000
```

Затем smoke-test: `GET /version` должен показать `model_version: baseline-v1`, один `POST /predict` — осмысленный ответ. В `app/model.py` допустимые версии: `baseline-v1`, `candidate-v2`; неизвестная версия отклоняется с ошибкой.

## 7. Тесты

```bash
pytest tests -q
```

16 тестов: `/health`, `/version`, успешный `/predict`, некорректный ввод (4 пробела, нет поля, >1000 символов, не-строка), правило `low_confidence`, откат на `baseline-v1`, отклонение неизвестной версии, quality gate passed/failed (2 сценария блокировки), вредоносный ввод, обрезка текста в логах. Модель в тестах подменяется заглушкой (`tests/fake_model.py`) — без сети и весов.

## 8. CI

`.github/workflows/ci.yml` (GitHub Actions): установка зависимостей → `pytest` → `prepare/evaluate/validate` → `publish` (только если gate прошёл) → загрузка отчётов как артефактов. Без платных API, ключей, GPU и скачивания больших моделей.

## 9. Docker

```bash
docker build -t ticket-router:latest .
docker run -d --name ticket-router-api -p 8000:8000 -e MODEL_VERSION=candidate-v2 ticket-router:latest

# smoke-test
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d "{\"text\": \"Prilozhenie padaet pri zapuske\"}"
```

Тег образа привязан к commit: `docker build -t ticket-router:$(git rev-parse --short HEAD) .`

## 10. Airflow

DAG `ticket_router_pipeline` (dags/ticket_router_dag.py, Airflow 3.x): `prepare_data >> evaluate_models >> validate_gate >> publish_release`, расписание ручное (`schedule=None`), `retries=1`. Задачи — `PythonOperator`, вызывающий `python -m pipeline.steps <step>` в корне проекта (`PROJECT_ROOT`).

**Важно (Windows):** Apache Airflow 3.x не поддерживает Windows напрямую (Unix-only модули `fcntl`, `signal.SIGALRM`). Два рабочих способа:

**Способ 1 (Linux/WSL/macOS, нативно):**
```bash
pip install apache-airflow==3.1.2
export AIRFLOW_HOME=$PWD/airflow_home
airflow db migrate
airflow dags list --output table
airflow dags test ticket_router_pipeline 2026-12-18   # разовый прогон всего DAG
```

**Способ 2 (Windows, в Docker-контейнере — использовано в проекте):**
```bash
# сервис уже запущен: docker run -d --name ticket-router-api -p 8000:8000 ticket-router:latest
docker exec ticket-router-api sh -c "pip install 'apache-airflow==3.1.2'"
docker exec -e AIRFLOW_HOME=/srv/app/airflow_home ticket-router-api sh -c \
  "mkdir -p \$AIRFLOW_HOME/dags && cp dags/*.py \$AIRFLOW_HOME/dags/ && cd /srv/app && airflow db migrate && airflow dags test ticket_router_pipeline 2026-12-18"
```

`airflow dags test` выполняет весь DAG последовательно — основной способ демонстрации. **Заблокированный запуск:** `python scripts/blocked_run.py` поднимает порог gate до 0.99, прогон завершается failed на `validate_gate`, `publish_release` не выполняется. **Повторный запуск:** `airflow dags test` с той же датой повторяет шаги, артефакты перезаписываются тем же содержимым, история фиксируется новыми run в MLflow. История прогонов: `python scripts/show_dag_runs.py` (в контейнере).

## 11. Мониторинг

- Каждый запрос к `/predict` пишет в `artifacts/logs/requests.jsonl`: `ts, request_id, model_version, category, confidence, status, latency_ms, input_len, input_preview (обрезан до 120 символов), error`.
- `GET /metrics` — сводка: количество запросов, error rate, средний и p95 latency (последние 500), распределение по версиям модели.
- **Сигнал качества после выпуска:** доля обращений, помеченных оператором как «неверная категория» (сбор обратной связи — CSV от операторов раз в неделю). Порог вмешательства: `error_rate > 15%` за день либо `accuracy обратной связи < 0.75` на неделе → разбор и возможный откат `MODEL_VERSION=baseline-v1`.
- Ресурсы: inference ~0.6–1.3 мс/запрос (CPU), память модели < 5 МБ — стоимость аренды/подписки нулевая.

## 12. Безопасность и данные

- Данные синтетические (сгенерированы для проекта), персональных данных нет; в логи текст обрезается до 120 символов.
- Лимит ввода: 1000 символов (422 при превышении); пустой запрос не доходит до модели.
- Тест рисков: `tests/test_security.py` — SQL/injection-подобная строка, переполнение ввода, не-строчный тип, проверка обрезки лога. Настоящие ключи отсутствуют; `.env` в `.gitignore`, есть `.env.example`.

## 13. Типичные сбои и решения

| Проблема | Решение |
|---|---|
| `503 Model artifact not found` | Запустить `python -m pipeline.steps all` |
| `Quality gate failed` в CI/локально | Посмотреть `artifacts/reports/eval_report.json`, ошибки в `errors_analysis.md`; не снижать порог без обоснования |
| MLflow UI пустой | Проверить `MLFLOW_TRACKING_URI=sqlite:///mlflow.db` и что запускали из корня проекта |
| Airflow: `DAG not found` | Проверить `AIRFLOW_HOME`, что папка `dags/` в `AIRFLOW_HOME/../dags` или задан `AIRFLOW__CORE__DAGS_FOLDER` |
| Docker: порт занят | `docker run -p 8001:8000 ...` |
| При повторном запуске pipeline | Безопасно: seed=42, артефакты детерминированы |

## 14. Известные ограничения

- Модель обучена на 80 синтетических обращениях — это учебный масштаб; в продакшене нужен реальный корпус и регулярная переоценка.
- Eval-набор v1 (24 случая) маленький; accuracy имеет широкие доверительные интервалы.
- Транслит и русско-английские смеси — основной источник ошибок (см. `errors_analysis.md`).
- Воспроизводимость: seed зафиксирован, но вероятности могут отличаться на <0.5% между платформами из-за BLAS.

## 15. Структура репозитория

```
project/
├── README.md                    этот файл
├── project_passport.md          паспорт проекта
├── requirements.txt             зафиксированные зависимости
├── .env.example                 имена переменных без секретов
├── .gitignore
├── app/                         FastAPI: main.py, model.py, config.py, logging_utils.py
├── pipeline/                    prepare.py, evaluate.py, quality_gate.py, publish.py, steps.py
├── dags/                        ticket_router_dag.py (Airflow)
├── eval/                        EVAL_README.md (рубрика, порог), eval_version.json
├── tests/                       test_api.py, test_quality_gate.py, test_security.py, fake_model.py
├── data/raw, data/processed     данные (синтетические)
├── artifacts/models             joblib-модели, current_release.json
├── artifacts/reports            eval_report.json, gate_result.json, errors_analysis.md
├── Dockerfile
└── .github/workflows/ci.yml     CI: тесты + quality gate + publish
```
