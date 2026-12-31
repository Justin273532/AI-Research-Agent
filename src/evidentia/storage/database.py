"""SQLite database initialization and connection helpers for EVIDENTIA.

Stores all 3 persistence layers in a single portable file (`data/evidentia.db`):
1. Search Query Cache (TTL-based)
2. Page Content Cache (URL -> cleaned text)
3. Full Research Run Ledger, Step Traces & Eval History
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
import stat
import threading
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
CREATE INDEX IF NOT EXISTS idx_research_runs_created_id ON research_runs(created_at DESC, run_id DESC);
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

REQUIRED_SCHEMA_COLUMNS: dict[str, frozenset[str]] = {
    "search_cache": frozenset({
        "cache_key",
        "provider",
        "normalized_query",
        "results_json",
        "created_at",
        "expires_at",
        "hit_count",
    }),
    "page_cache": frozenset({
        "canonical_url",
        "title",
        "domain",
        "authority_tier",
        "published_date",
        "cleaned_text",
        "word_count",
        "fetched_at",
        "expires_at",
        "hit_count",
    }),
    "page_cache_meta": frozenset({
        "canonical_url",
        "date_provenance",
    }),
    "research_runs": frozenset({
        "run_id",
        "topic",
        "depth",
        "created_at",
        "overall_consensus",
        "sources_count",
        "conflicts_count",
        "report_json",
    }),
    "research_steps": frozenset({
        "id",
        "run_id",
        "step_index",
        "timestamp",
        "stage",
        "action",
        "input_summary",
        "output_summary",
        "provider",
        "cache_hit",
        "duration_ms",
        "metadata_json",
    }),
    "eval_runs": frozenset({
        "eval_id",
        "suite_name",
        "created_at",
        "avg_composite",
        "avg_fact_recall",
        "avg_citation_integrity",
        "contradiction_accuracy",
        "eval_json",
    }),
}


def validate_database_schema(conn: sqlite3.Connection) -> list[str]:
    """Read-only check verifying every table and column required by cache, trace store, and evals exists."""
    existing_tables = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
    }
    issues: list[str] = []
    for table_name, required_cols in REQUIRED_SCHEMA_COLUMNS.items():
        if table_name not in existing_tables:
            issues.append(f"missing table '{table_name}'")
            continue
        actual_cols = {
            str(row[1]) for row in conn.execute(f'PRAGMA table_info("{table_name}");').fetchall()
        }
        missing_cols = sorted(required_cols - actual_cols)
        if missing_cols:
            issues.append(f"table '{table_name}' missing columns: {', '.join(missing_cols)}")
    return issues


_DB_CACHE_MAX_ENTRIES = 128
_DB_REGISTRY_LOCK = threading.Lock()
_DB_PATH_LOCKS: dict[str, threading.Lock] = {}
_DB_INSTANCES: dict[str, tuple[tuple[int, int], "Database"]] = {}


def _canonical_db_key(db_path: Path) -> str:
    return os.path.realpath(str(db_path))


def _file_identity_if_nonempty(db_path: Path) -> tuple[int, int] | None:
    try:
        st = os.lstat(db_path)
    except OSError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
        return None
    return (st.st_dev, st.st_ino)


def _get_path_lock(canonical_key: str) -> threading.Lock:
    with _DB_REGISTRY_LOCK:
        lock = _DB_PATH_LOCKS.get(canonical_key)
        if lock is None:
            if len(_DB_PATH_LOCKS) >= _DB_CACHE_MAX_ENTRIES:
                for key in list(_DB_PATH_LOCKS):
                    if not _DB_PATH_LOCKS[key].locked():
                        _DB_PATH_LOCKS.pop(key, None)
                        _DB_INSTANCES.pop(key, None)
                        if len(_DB_PATH_LOCKS) < _DB_CACHE_MAX_ENTRIES:
                            break
            lock = threading.Lock()
            _DB_PATH_LOCKS[canonical_key] = lock
        return lock


class Database:
    """Lightweight SQLite manager with WAL mode enabled for safe concurrent reads/writes.

    Each `connect()` call opens and closes a connection owned strictly by the calling thread
    (no shared cross-thread SQLite connections). Use `Database.for_path(path)` to reuse
    per-canonical-path schema initialization across repeated API/pipeline operations while
    keeping distinct database paths and deleted/replaced files strictly isolated.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.permission_warnings: list[str] = []
        self._ensure_private_storage()
        self._init_schema()

    @classmethod
    def for_path(cls, db_path: str | Path) -> "Database":
        """Return a reused `Database` handle per canonical path and file identity `(st_dev, st_ino)`.

        Avoids redundant `SCHEMA_SQL` executions on repeated requests while re-initializing
        automatically if the file is missing, empty, replaced (new inode), or a different path.
        In-place file overwrites that preserve the same inode and non-zero size while the process
        is running are not detected automatically; call `reset_schema_cache()` or restart.
        Never caches `:memory:` databases.
        """
        path = Path(db_path)
        if str(path) == ":memory:":
            return cls(path)
        canonical_key = _canonical_db_key(path)
        sig = _file_identity_if_nonempty(path)
        if sig is not None:
            with _DB_REGISTRY_LOCK:
                cached = _DB_INSTANCES.get(canonical_key)
                if cached is not None and cached[0] == sig:
                    return cached[1]
        path_lock = _get_path_lock(canonical_key)
        with path_lock:
            sig = _file_identity_if_nonempty(path)
            if sig is not None:
                with _DB_REGISTRY_LOCK:
                    cached = _DB_INSTANCES.get(canonical_key)
                    if cached is not None and cached[0] == sig:
                        return cached[1]
            instance = cls(path)
            sig_after = _file_identity_if_nonempty(path)
            if sig_after is not None:
                with _DB_REGISTRY_LOCK:
                    if len(_DB_INSTANCES) >= _DB_CACHE_MAX_ENTRIES:
                        oldest_key = next(iter(_DB_INSTANCES))
                        _DB_INSTANCES.pop(oldest_key, None)
                    _DB_INSTANCES[canonical_key] = (sig_after, instance)
            return instance

    @classmethod
    def reset_schema_cache(cls) -> None:
        """Clear memoized per-path `Database` instances (primarily for tests)."""
        with _DB_REGISTRY_LOCK:
            _DB_INSTANCES.clear()
            for key in list(_DB_PATH_LOCKS):
                if not _DB_PATH_LOCKS[key].locked():
                    _DB_PATH_LOCKS.pop(key, None)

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
    def connect(
        self,
        *,
        immediate: bool = False,
        read_transaction: bool = False,
    ) -> Iterator[sqlite3.Connection]:
        if immediate and read_transaction:
            raise ValueError("immediate and read_transaction cannot both be True")
        self._ensure_private_storage()
        explicit_tx = immediate or read_transaction
        if explicit_tx:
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
            elif read_transaction:
                conn.execute("BEGIN DEFERRED;")
            yield conn
            if explicit_tx:
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            else:
                conn.commit()
        except BaseException:
            if explicit_tx:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
            else:
                conn.rollback()
            raise
        finally:
            conn.close()
