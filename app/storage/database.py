"""SQLite schema management and connection helper."""

from __future__ import annotations

from pathlib import Path
import sqlite3

from app.errors import StorageError


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cache_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    normalized_question TEXT NOT NULL,
    original_question TEXT NOT NULL,
    kb_version TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    answered INTEGER NOT NULL,
    answer TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    evidence_status TEXT NOT NULL,
    verified_faq INTEGER NOT NULL DEFAULT 0,
    is_stale INTEGER NOT NULL DEFAULT 0,
    hit_count INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    last_accessed_at INTEGER NOT NULL,
    UNIQUE (normalized_question, kb_version, embedding_model)
);

CREATE INDEX IF NOT EXISTS idx_cache_lookup
    ON cache_entries (normalized_question, kb_version, embedding_model, is_stale);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    normalized_question TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    kb_version TEXT NOT NULL,
    evidence_status TEXT NOT NULL,
    rating INTEGER NOT NULL,
    relevance TEXT NOT NULL,
    issue_type TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL
);
"""


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with row access and initialized tables."""
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA_SQL)
        return conn
    except (OSError, sqlite3.Error) as exc:
        raise StorageError(f"Failed to initialize SQLite storage at {db_path}: {exc}") from exc
