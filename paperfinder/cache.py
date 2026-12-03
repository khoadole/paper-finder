"""A small persistent key-value cache for API and LLM responses.

Every external call goes through it, so re-running an evaluation is free and returns the same
results (search APIs change over time; a frozen cache keeps experiments reproducible).
"""

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


class Cache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self._db.commit()

    @staticmethod
    def make_key(namespace: str, request: Any) -> str:
        payload = json.dumps(request, sort_keys=True, ensure_ascii=False)
        return namespace + ":" + hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> Any | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM entries WHERE key = ?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO entries (key, value) VALUES (?, ?)",
                (key, json.dumps(value, ensure_ascii=False)),
            )
            self._db.commit()
