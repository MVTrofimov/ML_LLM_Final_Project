"""Step 2: evaluate — обучение baseline и кандидата, оценка на eval-наборе.

Входы:  data/processed/train.csv, data/processed/eval.jsonl
Выходы: artifacts/models/{baseline_v1,candidate_v2}.joblib,
        artifacts/reports/eval_report.json, artifacts/reports/errors_analysis.md
        MLflow runs (эксперимент ticket-router)
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from .mlflow_utils import get_git_commit

from app.config import settings

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "artifacts" / "models"
REPORTS = ROOT / "artifacts" / "reports"

THRESHOLD = 0.80  # порог главной метрики (зафиксирован до сравнения, см. eval/EVAL_README.md)


def build_baseline():
    """Baseline v1: TF-IDF символьные 2-4 граммы + LogReg(C=1)."""
    return Pipeline(
        [
            (
                "features",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1, sublinear_tf=True),
            ),
            ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=42)),
        ]
    )


def build_candidate():
    """Candidate v2: word 1-2 + char 2-5 граммы + LogReg(C=4, balanced)."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True),
            ),
            (
                "char",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "clf",
                LogisticRegression(
                    C=4.0, max_iter=2000, random_state=42, class_weight="balanced"
                ),
            ),
        ]
    )


def load_eval() -> list[dict]:
    path = ROOT / "data" / "processed" / "eval.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def eval_model(model, cases: list[dict], version_label: str) -> dict:
    """Оценка на eval-наборе: accuracy на normal + low_confidence_rate на invalid."""
    y_true, y_pred = [], []
    invalid_total, invalid_low_conf = 0, 0
    records = []
    t0 = time.perf_counter()
    for c in cases:
        probas = model.predict_proba([c["text"]])[0]
        classes = list(model.classes_)
        idx = int(np.argmax(probas))
        pred, conf = classes[idx], float(probas[idx])
        if c["case_type"] == "invalid":
            invalid_total += 1
            invalid_low_conf += int(conf < 0.5)
            ok = None
        else:
            ok = pred == c["expected_category"]
            y_true.append(c["expected_category"])
            y_pred.append(pred)
        records.append(
            {"id": c["id"], "expected": c["expected_category"], "predicted": pred,
             "confidence": round(conf, 4), "case_type": c["case_type"], "ok": ok}
        )
    infer_ms = (time.perf_counter() - t0) * 1000 / len(cases)

    accuracy = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    # Средняя уверенность на верных normal-прогнозах — показатель калибровки
    conf_ok = [r["confidence"] for r in records if r["ok"] is True]
    return {
        "version": version_label,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(f1, 4),
        "low_confidence_rate_invalid": round(invalid_low_conf / invalid_total, 4) if invalid_total else None,
        "avg_confidence_correct": round(float(np.mean(conf_ok)), 4) if conf_ok else None,
        "avg_inference_ms": round(infer_ms, 2),
        "cases": records,
        "errors": [r for r in records if r["ok"] is False],
    }


def evaluate(run_mlflow: bool = True) -> dict:
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    cases = load_eval()
    eval_sha = hashlib.sha256(
        (ROOT / "data" / "processed" / "eval.jsonl").read_bytes()
    ).hexdigest()[:16]

    models = {
        "baseline-v1": build_baseline(),
        "candidate-v2": build_candidate(),
    }

    results = {}
    run_ids = {}
    mlflow_mod = None
    try:
        import mlflow as mlflow_mod

        mlflow_mod.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow_mod.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
    except Exception as e:
        print(f"[mlflow] disabled: {type(e).__name__}: {e}")
        mlflow_mod = None

    for label, pipe in models.items():
        t0 = time.perf_counter()
        pipe.fit(train["text"], train["category"])
        train_time = round(time.perf_counter() - t0, 2)

        res = eval_model(pipe, cases, label)
        res["train_time_s"] = train_time

        path = MODELS / ("baseline_v1.joblib" if label == "baseline-v1" else "candidate_v2.joblib")
        joblib.dump(pipe, path)

        if run_mlflow and mlflow_mod is not None:
            tags = {
                "git_commit": get_git_commit() or "n/a",
                "eval_sha256_16": eval_sha,
                "eval_version": "v1",
                "model_version": label,
                "python_version": platform.python_version(),
            }
            params = {
                "model_type": "sklearn-tfidf-logreg",
                "vectorizer": "char_wb_2_4" if label == "baseline-v1" else "word_1_2+char_wb_2_5",
                "C": 1.0 if label == "baseline-v1" else 4.0,
                "class_weight": "none" if label == "baseline-v1" else "balanced",
                "seed": 42,
                "train_rows": len(train),
                "eval_rows": len(cases),
            }
            with mlflow_mod.start_run(run_name=f"eval-{label}"):
                mlflow_mod.log_params(params)
                mlflow_mod.log_metrics(
                    {
                        "accuracy": res["accuracy"],
                        "macro_f1": res["macro_f1"],
                        "low_confidence_rate_invalid": res["low_confidence_rate_invalid"] or 0.0,
                        "avg_inference_ms": res["avg_inference_ms"],
                        "train_time_s": train_time,
                    }
                )
                mlflow_mod.set_tags(tags)
                mlflow_mod.log_artifact(str(path), artifact_path="model")
                mlflow_mod.log_artifact(str(ROOT / "data" / "processed" / "eval.jsonl"), artifact_path="eval")
                run_ids[label] = mlflow_mod.active_run().info.run_id

        results[label] = res

    # Выбор выпускаемой версии: лучшая accuracy; при равенстве — лучшая калибровка
    # (средняя уверенность на верных прогнозах) и меньшее время инференса.
    def rank(label: str):
        r = results[label]
        return (r["accuracy"], r["avg_confidence_correct"] or 0.0, -r["avg_inference_ms"])

    chosen = max(results, key=rank)

    report = {
        "threshold": THRESHOLD,
        "eval_sha256_16": eval_sha,
        "python": platform.python_version(),
        "results": {k: {kk: vv for kk, vv in v.items() if kk != "cases"} for k, v in results.items()},
        "cases": {k: v["cases"] for k, v in results.items()},
        "chosen": chosen,
        "run_ids": run_ids,
    }
    (REPORTS / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Разбор ошибок (минимум 2 ошибочных случая — требование задания)
    errs = results[chosen]["errors"]
    lines = ["# Разбор ошибок выбранной версии\n"]
    for i, e in enumerate(errs[:5], 1):
        lines.append(
            f"{i}. `{e['id']}`: ожидалось **{e['expected']}**, получено **{e['predicted']}** "
            f"(уверенность {e['confidence']})."
        )
    if len(errs) < 2:
        lines.append(
            f"\nОшибок меньше двух ({len(errs)}). Дополнительно ниже — самые неуверенные прогнозы "
            "как кандидаты на разбор."
        )
        unsure = sorted(results[chosen]["cases"], key=lambda r: r["confidence"])[:3]
        for i, e in enumerate(unsure, 1):
            lines.append(
                f"- `{e['id']}`: {e['expected']} -> {e['predicted']} (conf={e['confidence']})"
            )
    (REPORTS / "errors_analysis.md").write_text("\n".join(lines), encoding="utf-8")

    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2)[:3000])
