"""Deterministic SQLite disk cache for LLM prompts and structured responses.

Cache entries are keyed by (model, prompt_hash, seed, temperature, schema_name)
so multi-seed rollouts (Day 6) and exact offline replay (`--from-cache`, Day 7)
are completely reproducible and never collide.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "llm_cache.sqlite"
DEFAULT_V2_CACHE_PATH = PROJECT_ROOT / "data" / "cache" / "llm_cache_v2.sqlite"


def hash_prompt(system_prompt: str, user_prompt: str, schema_name: str = "") -> str:
    """Compute a deterministic SHA-256 hex digest for a (system, user, schema) prompt."""
    payload = json.dumps(
        {
            "system": system_prompt,
            "user": user_prompt,
            "schema": schema_name,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _format_temperature(temperature: float) -> str:
    """Canonical string key for floating-point temperature to avoid SQLite float drift."""
    return f"{float(temperature):.6f}"


class DiskCache:
    """Thread-safe SQLite-backed disk cache (WAL mode) for LLM responses."""

    def __init__(self, db_path: Path | str = DEFAULT_CACHE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=30000;")
            self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    model TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    seed INTEGER NOT NULL,
                    temperature TEXT NOT NULL,
                    schema_name TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    metadata_json TEXT,
                    PRIMARY KEY (model, prompt_hash, seed, temperature, schema_name)
                )
                """
            )
            self._conn.commit()

    def get(
        self,
        *,
        model: str,
        prompt_hash: str,
        seed: int,
        temperature: float,
        schema_name: str = "",
    ) -> str | None:
        """Return cached response text if present, otherwise None."""
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT response_text
                FROM llm_cache
                WHERE model = ?
                  AND prompt_hash = ?
                  AND seed = ?
                  AND temperature = ?
                  AND schema_name = ?
                """,
                (model, prompt_hash, int(seed), _format_temperature(temperature), schema_name),
            )
            row = cur.fetchone()
        return str(row[0]) if row is not None else None

    def set(
        self,
        *,
        model: str,
        prompt_hash: str,
        seed: int,
        temperature: float,
        response_text: str,
        schema_name: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or replace a cached response entry."""
        now_utc = datetime.now(timezone.utc).isoformat()
        meta_str = json.dumps(metadata, sort_keys=True) if metadata is not None else None
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    model, prompt_hash, seed, temperature, schema_name,
                    response_text, created_at_utc, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model,
                    prompt_hash,
                    int(seed),
                    _format_temperature(temperature),
                    schema_name,
                    response_text,
                    now_utc,
                    meta_str,
                ),
            )
            self._conn.commit()

    def has(
        self,
        *,
        model: str,
        prompt_hash: str,
        seed: int,
        temperature: float,
        schema_name: str = "",
    ) -> bool:
        return (
            self.get(
                model=model,
                prompt_hash=prompt_hash,
                seed=seed,
                temperature=temperature,
                schema_name=schema_name,
            )
            is not None
        )

    def count(self) -> int:
        with self._lock:
            cur = self._conn.execute("SELECT COUNT(*) FROM llm_cache")
            row = cur.fetchone()
        return int(row[0]) if row is not None else 0

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM llm_cache")
            self._conn.commit()

    def checkpoint(self) -> None:
        """Flush WAL journal into the main SQLite file so the DB is self-contained for handoff."""
        with self._lock:
            self._conn.commit()
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.Error:
                pass
            self._conn.close()

    def __enter__(self) -> DiskCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
