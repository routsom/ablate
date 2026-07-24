"""Response cache — avoids redundant LLM calls across overlapping ablation sets."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


class ResponseCache:
    """SQLite-backed cache keyed on (context_hash, params)."""

    def __init__(self, db_path: str | Path | None = None):
        if db_path is None:
            cache_dir = Path(".ablate")
            cache_dir.mkdir(exist_ok=True)
            db_path = cache_dir / "cache.db"
        self.db_path = Path(db_path)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache "
            "(context_hash TEXT PRIMARY KEY, response TEXT, cost_usd REAL)"
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _hash(messages: list[dict[str, str]], params: dict[str, Any]) -> str:
        blob = json.dumps({"messages": messages, "params": params}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(
        self, messages: list[dict[str, str]], params: dict[str, Any]
    ) -> tuple[str, float] | None:
        key = self._hash(messages, params)
        row = self._conn.execute(
            "SELECT response, cost_usd FROM cache WHERE context_hash = ?", (key,)
        ).fetchone()
        if row:
            self.hits += 1
            return row[0], row[1]
        self.misses += 1
        return None

    def put(
        self,
        messages: list[dict[str, str]],
        params: dict[str, Any],
        response: str,
        cost_usd: float,
    ) -> None:
        key = self._hash(messages, params)
        self._conn.execute(
            "INSERT OR REPLACE INTO cache (context_hash, response, cost_usd) VALUES (?, ?, ?)",
            (key, response, cost_usd),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
