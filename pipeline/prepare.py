"""Step 1: prepare — нормализация сырых данных и eval-набора.

Входы:  data/raw/tickets.csv, data/raw/eval.csv
Выходы: data/processed/train.csv, data/processed/eval.jsonl, eval/eval_version.json
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
EVAL_DIR = ROOT / "eval"

CATEGORIES = ["billing", "technical", "general", "other"]
VERSION = "v1"


def _clean_text(t: str) -> str:
    return " ".join(str(t).split())


def prepare() -> dict:
    PROC.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(RAW / "tickets.csv")
    eval_df = pd.read_csv(RAW / "eval.csv")

    train_df["text"] = train_df["text"].map(_clean_text)
    eval_df["text"] = extract_eval_texts(eval_df)

    train_df = train_df.drop_duplicates(subset=["id"]).reset_index(drop=True)
    train_df = train_df[train_df["category"].isin(CATEGORIES)]

    # eval.jsonl: вход, ожидаемый результат, категория, тип случая.
    # Для invalid-случаев category=invalid; для normal/borderline — целевая категория.
    records = []
    for _, row in eval_df.iterrows():
        ct = row.get("case_type", "normal")
        case_type = ct if ct in ("normal", "borderline", "invalid") else "normal"
        records.append(
            {
                "id": row["id"],
                "text": row["text"],
                "expected_category": row["category"],
                "case_type": case_type,
            }
        )

    eval_path = PROC / "eval.jsonl"
    with open(eval_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    train_path = PROC / "train.csv"
    train_df.to_csv(train_path, index=False, encoding="utf-8")

    # Версия eval-набора: количество + sha256 содержимого
    eval_bytes = eval_path.read_bytes()
    sha = hashlib.sha256(eval_bytes).hexdigest()[:16]
    version_info = {
        "version": VERSION,
        "n_cases": len(records),
        "n_normal": sum(r["case_type"] == "normal" for r in records),
        "n_invalid": sum(r["case_type"] == "invalid" for r in records),
        "sha256_16": sha,
        "source": ["data/raw/eval.csv"],
        "threshold_accuracy": 0.80,
    }
    (EVAL_DIR / "eval_version.json").write_text(
        json.dumps(version_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return version_info


def extract_eval_texts(eval_df: pd.DataFrame) -> pd.Series:
    return eval_df["text"].map(_clean_text)


if __name__ == "__main__":
    info = prepare()
    print(json.dumps(info, ensure_ascii=False, indent=2))
