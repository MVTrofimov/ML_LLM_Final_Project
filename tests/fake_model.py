"""Заглушка модели для тестов (без весов и сети)."""
from __future__ import annotations

import numpy as np


class FakeModel:
    classes_ = ["billing", "technical", "general", "other"]

    def predict_proba(self, texts):
        rows = []
        for t in texts:
            t_lower = t.lower()
            if any(k in t_lower for k in ["refund", "oplat", "schet", "invoice", "charge", "плат", "списан"]):
                rows.append(np.array([0.9, 0.04, 0.03, 0.03]))
            elif any(k in t_lower for k in ["crash", "error", "padaet", "ne rabotaet", "вылет", "ошибк"]):
                rows.append(np.array([0.03, 0.9, 0.04, 0.03]))
            elif any(k in t_lower for k in ["parol", "password", "kak", "how", "пароль"]):
                rows.append(np.array([0.03, 0.04, 0.9, 0.03]))
            else:
                rows.append(np.array([0.25, 0.25, 0.25, 0.25]))
        return np.array(rows)
