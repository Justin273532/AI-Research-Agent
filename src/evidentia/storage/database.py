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

from evidentia.security import (
    create_private_file_if_missing,
    prepare_private_directory,
    reject_symlink_path,
    restrict_file_permissions,
)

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

CREATE TABLE IF NOT EXISTS page_cache_meta (
    canonical_url TEXT PRIMARY KEY,
    date_provenance TEXT NOT NULL DEFAULT 'unknown',
    FOREIGN KEY (canonical_url) REFERENCES page_cache(canonical_url) ON DELETE CASCADE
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

CREATE INDEX IF NOT EXISTS idx_search_cache_expires ON search_cache(expires_at);
CREATE INDEX IF NOT EXISTS idx_page_cache_expires ON page_cache(expires_at);
CREATE INDEX IF NOT EXISTS idx_search_cache_expires_key ON search_cache(expires_at, cache_key);
CREATE INDEX IF NOT EXISTS idx_page_cache_expires_key ON page_cache(expires_at, canonical_url);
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
        self.permission_warnings: list[str] = []
        self._ensure_private_storage()
        self._init_schema()

    def _database_file_paths(self) -> tuple[Path, Path, Path]:
        return (
            self.db_path,
            Path(f"{self.db_path}-wal"),
            Path(f"{self.db_path}-shm"),
        )

    def _reject_database_symlinks(self) -> None:
        if str(self.db_path) == ":memory:":
            return
        for candidate in self._database_file_paths():
            reject_symlink_path(candidate, label="SQLite database file")

    def _record_warnings(self, warnings: list[str]) -> None:
        for warning in warnings:
            if warning not in self.permission_warnings:
                self.permission_warnings.append(warning)

    def _ensure_private_storage(self) -> None:
        """Enforce directory, symlink, private creation, and 0600 file invariants before opening SQLite."""
        if str(self.db_path) == ":memory:":
            return
        self._reject_database_symlinks()
        self._record_warnings(prepare_private_directory(self.db_path.parent))
        self._reject_database_symlinks()
        self._record_warnings(create_private_file_if_missing(self.db_path))
        self._record_warnings(self._restrict_database_files())

    def _restrict_database_files(self) -> list[str]:
        if str(self.db_path) == ":memory:":
            return []
        warnings: list[str] = []
        for idx, candidate in enumerate(self._database_file_paths()):
            reject_symlink_path(candidate, label="SQLite database file")
            warnings.extend(restrict_file_permissions(candidate, missing_ok=idx > 0))
        return warnings

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            self._record_warnings(self._restrict_database_files())
        # Re-check after closing in case SQLite created or touched WAL files during commit/checkpoint
        self._record_warnings(self._restrict_database_files())

    @contextmanager
    def connect(self, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        self._ensure_private_storage()
        if immediate:
            conn = sqlite3.connect(self.db_path, timeout=15.0, isolation_level=None)
        else:
            conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            self._record_warnings(self._restrict_database_files())
            conn.execute("PRAGMA foreign_keys=ON;")
            if immediate:
                conn.execute("BEGIN IMMEDIATE;")
            yield conn
            if immediate:
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            else:
                conn.commit()
        except BaseException:
            if immediate:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
            else:
                conn.rollback()
            raise
        finally:
            conn.close()
