"""SQLite database initialization and connection helpers for EVIDENTIA.

Stores all 3 persistence layers in a single portable file (`data/evidentia.db`):
1. Search Query Cache (TTL-based)
2. Page Content Cache (URL -> cleaned text)
3. Full Research Run Ledger, Step Traces & Eval History
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

from evidentia.security import restrict_file_permissions

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS search_cache (
    cache_key TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    normalized_query TEXT NOT NULL,
    results_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS page_cache (
    canonical_url TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    domain TEXT NOT NULL,
    authority_tier TEXT NOT NULL,
    published_date TEXT,
    cleaned_text TEXT NOT NULL,
    word_count INTEGER NOT NULL DEFAULT 0,
    fetched_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS research_runs (
    run_id TEXT PRIMARY KEY,
    topic TEXT NOT NULL,
    depth TEXT NOT NULL,
    created_at TEXT NOT NULL,
    overall_consensus REAL NOT NULL,
    sources_count INTEGER NOT NULL,
    conflicts_count INTEGER NOT NULL,
    report_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    stage TEXT NOT NULL,
    action TEXT NOT NULL,
    input_summary TEXT NOT NULL,
    output_summary TEXT NOT NULL,
    provider TEXT NOT NULL,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (run_id) REFERENCES research_runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_steps_run_id ON research_steps(run_id, step_index);

CREATE TABLE IF NOT EXISTS eval_runs (
    eval_id TEXT PRIMARY KEY,
    suite_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    avg_composite REAL NOT NULL,
    avg_fact_recall REAL NOT NULL,
    avg_citation_integrity REAL NOT NULL,
    contradiction_accuracy REAL NOT NULL,
    eval_json TEXT NOT NULL
);
"""


class Database:
    """Lightweight SQLite manager with WAL mode enabled for safe concurrent reads/writes."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
        restrict_file_permissions(self.db_path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        finally:
            conn.close()
