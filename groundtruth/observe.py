"""Наблюдаемость: sqlite-трейс каждого запроса + выборка для дашборда."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class Tracer:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL, question TEXT, latency_ms INTEGER, tokens INTEGER,
                    sources TEXT, answer_chars INTEGER
                )"""
            )

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def log(self, question: str, latency_ms: int, tokens: int | None, sources: list[dict], answer_chars: int) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO traces (ts, question, latency_ms, tokens, sources, answer_chars) VALUES (?,?,?,?,?,?)",
                (time.time(), question, latency_ms, tokens, json.dumps(sources, ensure_ascii=False), answer_chars),
            )
            return int(cur.lastrowid)

    def list(self, limit: int = 20) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT id, ts, question, latency_ms, tokens, sources, answer_chars FROM traces ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [
            {
                "id": r[0],
                "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r[1])),
                "question": r[2],
                "latency_ms": r[3],
                "tokens": r[4],
                "n_sources": len(json.loads(r[5])),
                "answer_chars": r[6],
            }
            for r in rows
        ]
