"""Демонстрационные запросы к сервису: заполняют лог для /metrics и паспорта.

Запуск при поднятом сервисе: python scripts/demo_requests.py [base_url]
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
import urllib.error

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8001"

CASES = [
    ("I was charged twice, refund please", "billing"),
    ("Oplata proshla, no podpiska ne aktivirovalas", "billing"),
    ("Prilozhenie padaet pri zapuske na Android 14", "technical"),
    ("App crashes every time I open settings", "technical"),
    ("Kak pomenyat parol ot akkaunta?", "general"),
    ("How do I enable two-factor authentication?", "general"),
    ("Do you have a partner program for agencies?", "other"),
    ("!!!???", None),
    ("", None),  # невалидный -> 422
]


def main() -> None:
    results = []
    for text, expected in CASES:
        t0 = time.perf_counter()
        req = urllib.request.Request(
            BASE + "/predict",
            data=json.dumps({"text": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                status = resp.status
        except urllib.error.HTTPError as e:
            body = {"error": e.code}
            status = e.code
        dt = (time.perf_counter() - t0) * 1000
        ok = (body.get("category") == expected) if expected else status == 422
        results.append({"text": text[:40], "status": status, "category": body.get("category"),
                        "confidence": body.get("confidence"), "expected": expected, "ok": ok,
                        "client_latency_ms": round(dt, 1)})
        print(json.dumps(results[-1], ensure_ascii=False))

    with urllib.request.urlopen(BASE + "/metrics", timeout=10) as resp:
        metrics = json.loads(resp.read().decode("utf-8"))
    print("METRICS:", json.dumps(metrics, ensure_ascii=False))
    print(f"\nOK: {sum(r['ok'] for r in results)}/{len(results)}")


if __name__ == "__main__":
    main()
