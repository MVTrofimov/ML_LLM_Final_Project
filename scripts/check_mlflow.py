"""Проверка MLflow-базы: количество runs и их привязка к коммитам."""
import sqlite3

conn = sqlite3.connect("mlflow.db")
print("runs:", conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
for row in conn.execute("SELECT run_uuid, name, status FROM runs ORDER BY start_time"):
    print(" | ".join(row))
print("--- tags (git_commit):")
for row in conn.execute("SELECT run_uuid, value FROM tags WHERE key='git_commit'"):
    print(row[0][:8], "->", row[1][:12])
