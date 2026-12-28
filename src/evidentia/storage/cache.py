"""Two-layer TTL cache (Search Queries + Extracted Page Content) backed by SQLite.

Reduces repeated API calls dramatically, keeping EVIDENTIA comfortably inside $0 free tiers.

Cache key contract & legacy policy:
- Search keys use `SEARCH_CACHE_KEY_VERSION` (`v4::...` SHA-256), isolating lookups from
  older `v2`/`v3` rows that could hold pre-provenance Wikipedia extracts or Hacker News
  discussion text attached to linked external URLs.
- Page keys use `PAGE_CACHE_KEY_VERSION` (`v4::<canonical_url>`), where `<canonical_url>`
  applies conservative resource normalization (scheme/host case, empty root path -> `/`,
  fragment stripping, and removal of explicitly supported ad/campaign tracking parameters)
  while preserving distinct origins (scheme, host, explicit port), path slashes/casing,
  and ordered/repeated/blank query parameters.
- Legacy unversioned, `v2`, and `v3` cache rows are never read by `v4` lookups and are never
  destructively migrated or deleted on startup; they expire naturally via TTL
  (`clear(expired_only=True)`) or explicit `clear()`.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import hashlib
import json
import re
import sqlite3
import threading
from typing import Any
from urllib.parse import unquote_plus, urlsplit, urlunsplit

from evidentia.models.schemas import AuthorityTier, DateProvenance, SearchResult
from evidentia.retrieval.extractor import coerce_date_provenance, normalize_date
from evidentia.storage.database import Database

SEARCH_CACHE_KEY_VERSION = "v4"
PAGE_CACHE_KEY_VERSION = "v4"

# Bounded proactive cache expiry housekeeping defaults (no background polling thread).
DEFAULT_PRUNE_BATCH_SIZE = 100
DEFAULT_PRUNE_SCAN_LIMIT = 500
DEFAULT_PRUNE_INTERVAL_SECONDS = 300.0
DEFAULT_PRUNE_WRITE_THRESHOLD = 25
_SQLITE_DELETE_CHUNK = 250
# Per-table progressive cursors: `(window_cursor, after_cursor)`.
# - `window_cursor` scans `expires_at <= now + 15h` first so real expired rows are never starved.
# - `after_cursor` progressively scans `expires_at > now + 15h` with remaining budget so malformed
#   timestamps anywhere in the index (e.g. `2026-99-99-corrupt`, `not-a-timestamp`) are still pruned.
TablePruneCursors = tuple[tuple[str, str] | None, tuple[str, str] | None]

# Explicitly supported ad/campaign tracking parameters safe to strip without collapsing
# semantic resource identifiers (intentionally excludes generic keys such as `ref`, `si`, `spm`).
TRACKING_QUERY_PARAMS = frozenset({
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "utm_id",
    "fbclid",
    "gclid",
    "dclid",
    "msclkid",
    "mc_cid",
    "mc_eid",
    "igshid",
})


def normalize_query(query: str) -> str:
    """Normalize search queries so minor casing/whitespace differences still hit cache."""
    # Keep semantic symbols and search operators (e.g. C++ and C# are different).
    cleaned = query.strip().lower().rstrip("?!")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _normalize_netloc(netloc: str) -> str:
    """Lowercase only the host/port portion of netloc while preserving userinfo and explicit ports."""
    if "@" in netloc:
        userinfo, hostport = netloc.rsplit("@", 1)
        return f"{userinfo}@{hostport.lower()}"
    return netloc.lower()


def _filter_tracking_query(raw_query: str, *, has_query_delimiter: bool) -> tuple[str, bool]:
    """Remove only explicitly supported tracking params while preserving order, repeats, empty segments, and `?`.

    Returns `(clean_query, keep_query_delimiter)`.
    """
    if not has_query_delimiter:
        return "", False
    if raw_query == "":
        # Explicit empty query (`/path?`) remains distinct from `/path`.
        return "", True
    kept: list[str] = []
    for segment in raw_query.split("&"):
        if segment != "":
            raw_key = segment.split("=", 1)[0]
            if unquote_plus(raw_key).lower() in TRACKING_QUERY_PARAMS:
                continue
        kept.append(segment)
    if not kept:
        # All segments were explicitly stripped tracking parameters (e.g. `/path?utm_source=hn` -> `/path`).
        return "", False
    return "&".join(kept), True


def canonicalize_url(url: str) -> str:
    """Conservatively normalize a resource URL without collapsing distinct paths, queries, or origins.

    Normalizes:
    - Scheme and host casing (`HTTPS://Example.COM` -> `https://example.com`)
    - Empty path on an authority to `/` (`https://example.com` -> `https://example.com/`)
    - Client-side `#fragment` removal
    - Explicit tracking query parameter removal (`TRACKING_QUERY_PARAMS`)

    Preserves:
    - Origin distinctions (`http` vs `https`, `www.` vs apex, explicit ports)
    - Path trailing slashes and case (`/path` vs `/path/`, `/Docs` vs `/docs`)
    - Query parameter order, repeated keys, blank/empty segments (`?`, `?&`, `a=1&&b=2`,
      `?&a=1`, `?a=1&`, `?flag` vs `?flag=` vs absent), and non-tracking parameters such as `ref`.
    """
    raw = url.strip()
    has_query_delimiter = "?" in raw.split("#", 1)[0]
    parts = urlsplit(raw)
    scheme = parts.scheme.lower() or "https"
    netloc = _normalize_netloc(parts.netloc)
    path = parts.path if parts.path else "/"
    clean_query, keep_query_delimiter = _filter_tracking_query(
        parts.query,
        has_query_delimiter=has_query_delimiter,
    )
    base = urlunsplit((scheme, netloc, path, clean_query, ""))
    if keep_query_delimiter and not clean_query:
        return f"{base}?"
    return base


def make_page_cache_key(url: str) -> str:
    """Build the versioned `page_cache` key from the conservatively canonicalized resource URL."""
    return f"{PAGE_CACHE_KEY_VERSION}::{canonicalize_url(url)}"


def _make_search_key(provider: str, normalized_query: str, max_results: int) -> str:
    # Version the key: old normalized queries could have collided across meanings.
    raw = f"{SEARCH_CACHE_KEY_VERSION}::{provider.lower()}::{normalized_query}::{max_results}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _is_expired(expires_at_iso: str, now: datetime | None = None) -> bool:
    if not isinstance(expires_at_iso, str) or not expires_at_iso.strip():
        return True
    try:
        exp = datetime.fromisoformat(expires_at_iso.strip())
        exp_utc = _normalize_utc(exp)
        current = _normalize_utc(now) if now is not None else _utc_now()
        return current >= exp_utc
    except ValueError:
        return True


def _prune_table_in_conn(
    conn: sqlite3.Connection,
    *,
    table: str,
    pk_col: str,
    now: datetime,
    max_rows: int | None,
    max_scan: int | None,
    start_cursors: TablePruneCursors = (None, None),
) -> tuple[int, TablePruneCursors]:
    """Delete expired/malformed rows from one cache table via covering-index seeks and conditional DELETE.

    Uses pure row-value covering-index seeks `(expires_at, pk_col) > (?, ?)` (O(log N + max_scan)),
    deletes conditionally on `(pk_col, expires_at)` so concurrent refreshes cannot be evicted, and
    maintains two progressive cursors:
    1. `window_cursor` over `expires_at <= now + 15h` (always prioritized first; covers all valid
       UTC/offset/naive expired timestamps including UTC+14:00 without starvation).
    2. `after_cursor` over `expires_at > now + 15h` (uses remaining bounded scan budget so malformed
       timestamps sorting anywhere after `now + 15h`, such as `2026-99-99-corrupt`, are pruned too).
    """
    if (table, pk_col) not in {("search_cache", "cache_key"), ("page_cache", "canonical_url")}:
        raise ValueError(f"Unsupported cache table: {table}.{pk_col}")
    if max_rows is not None and max_rows <= 0:
        return 0, start_cursors
    if max_scan is not None and max_scan <= 0:
        return 0, start_cursors

    # Any valid ISO-8601 timestamp with offset up to UTC+14:00 that is <= `now` sorts <= `now + 15h`.
    upper_iso = (now + timedelta(hours=15)).isoformat()
    window_cursor, after_cursor = start_cursors
    if window_cursor is not None and window_cursor[0] > upper_iso:
        window_cursor = None
    if after_cursor is not None and after_cursor[0] <= upper_iso:
        after_cursor = None

    deleted = 0
    scanned = 0

    def _delete_expired_from_rows(rows: list[sqlite3.Row]) -> tuple[bool, tuple[str, str] | None]:
        nonlocal deleted
        expired_pairs = [
            (str(r[pk_col]), str(r["expires_at"]))
            for r in rows
            if _is_expired(r["expires_at"], now)
        ]
        truncated = False
        if max_rows is not None and len(expired_pairs) > (max_rows - deleted):
            expired_pairs = expired_pairs[: max_rows - deleted]
            truncated = True
        if expired_pairs:
            res = conn.executemany(
                f"DELETE FROM {table} WHERE {pk_col} = ? AND expires_at = ?",
                expired_pairs,
            )
            deleted += max(0, res.rowcount)
        if truncated and expired_pairs:
            last_pk, last_exp = expired_pairs[-1]
            return True, (last_exp, last_pk)
        return False, (str(rows[-1]["expires_at"]), str(rows[-1][pk_col]))

    # Phase 1: Prioritized bounded scan over `expires_at <= now + 15h`.
    while True:
        if max_rows is not None and deleted >= max_rows:
            return deleted, (window_cursor, after_cursor)
        if max_scan is not None and scanned >= max_scan:
            return deleted, (window_cursor, after_cursor)

        limit = _SQLITE_DELETE_CHUNK
        if max_scan is not None:
            limit = min(limit, max_scan - scanned)
        if limit <= 0:
            return deleted, (window_cursor, after_cursor)

        if window_cursor is None:
            rows = conn.execute(
                f"""
                SELECT {pk_col}, expires_at
                FROM {table}
                WHERE expires_at <= ?
                ORDER BY expires_at ASC, {pk_col} ASC
                LIMIT ?
                """,
                (upper_iso, limit),
            ).fetchall()
        else:
            last_exp, last_pk = window_cursor
            rows = conn.execute(
                f"""
                SELECT {pk_col}, expires_at
                FROM {table}
                WHERE expires_at <= ?
                  AND (expires_at, {pk_col}) > (?, ?)
                ORDER BY expires_at ASC, {pk_col} ASC
                LIMIT ?
                """,
                (upper_iso, last_exp, last_pk, limit),
            ).fetchall()

        if not rows:
            window_cursor = None
            break

        scanned += len(rows)
        truncated, next_pos = _delete_expired_from_rows(rows)
        window_cursor = next_pos
        if truncated:
            return deleted, (window_cursor, after_cursor)
        if len(rows) < limit:
            window_cursor = None
            break

    # Phase 2: Bounded progressive sweep over `expires_at > now + 15h` (catches malformed timestamps
    # anywhere in the future range without adding an OR/GLOB full-index scan).
    while True:
        if max_rows is not None and deleted >= max_rows:
            return deleted, (None, after_cursor)
        if max_scan is not None and scanned >= max_scan:
            return deleted, (None, after_cursor)

        limit = _SQLITE_DELETE_CHUNK
        if max_scan is not None:
            limit = min(limit, max_scan - scanned)
        if limit <= 0:
            return deleted, (None, after_cursor)

        if after_cursor is None:
            rows = conn.execute(
                f"""
                SELECT {pk_col}, expires_at
                FROM {table}
                WHERE expires_at > ?
                ORDER BY expires_at ASC, {pk_col} ASC
                LIMIT ?
                """,
                (upper_iso, limit),
            ).fetchall()
        else:
            # Invariant: `after_cursor[0] > upper_iso`, so row-value seek alone stays strictly in `> upper_iso`.
            last_exp, last_pk = after_cursor
            rows = conn.execute(
                f"""
                SELECT {pk_col}, expires_at
                FROM {table}
                WHERE (expires_at, {pk_col}) > (?, ?)
                ORDER BY expires_at ASC, {pk_col} ASC
                LIMIT ?
                """,
                (last_exp, last_pk, limit),
            ).fetchall()

        if not rows:
            return deleted, (None, None)

        scanned += len(rows)
        truncated, next_pos = _delete_expired_from_rows(rows)
        after_cursor = next_pos
        if truncated:
            return deleted, (None, after_cursor)
        if len(rows) < limit:
            return deleted, (None, None)


class ResearchCache:
    """Persistent SQLite cache for search API responses and scraped page contents.

    Supports deterministic clock injection and amortized, bounded transactional expiry
    housekeeping on writes as well as explicit `prune_expired()` and `clear(expired_only=True)`.
    """

    def __init__(
        self,
        db: Database,
        ttl_hours: int = 72,
        *,
        clock: Callable[[], datetime] | None = None,
        auto_prune: bool = True,
        prune_batch_size: int = DEFAULT_PRUNE_BATCH_SIZE,
        prune_scan_limit: int = DEFAULT_PRUNE_SCAN_LIMIT,
        prune_interval_seconds: float = DEFAULT_PRUNE_INTERVAL_SECONDS,
        prune_write_threshold: int = DEFAULT_PRUNE_WRITE_THRESHOLD,
    ) -> None:
        self.db = db
        self.ttl_hours = ttl_hours
        self._clock = clock or _utc_now
        self.auto_prune = auto_prune
        self.prune_batch_size = max(1, int(prune_batch_size))
        self.prune_scan_limit = max(self.prune_batch_size, int(prune_scan_limit))
        self.prune_interval_seconds = max(0.0, float(prune_interval_seconds))
        self.prune_write_threshold = max(1, int(prune_write_threshold))
        self._housekeeping_lock = threading.Lock()
        self._last_prune_at: datetime | None = None
        self._writes_since_prune: int = 0
        self._prune_cursors: dict[str, TablePruneCursors] = {
            "search_cache": (None, None),
            "page_cache": (None, None),
        }

    def _now(self) -> datetime:
        return _normalize_utc(self._clock())

    def _should_auto_prune(self, now: datetime) -> bool:
        if not self.auto_prune:
            return False
        with self._housekeeping_lock:
            if self._last_prune_at is None:
                return True
            if self._writes_since_prune + 1 >= self.prune_write_threshold:
                return True
            return (now - self._last_prune_at).total_seconds() >= self.prune_interval_seconds

    def _snapshot_cursors(self) -> dict[str, TablePruneCursors]:
        with self._housekeeping_lock:
            return dict(self._prune_cursors)

    def _record_housekeeping_state(
        self,
        *,
        did_prune: bool,
        now: datetime,
        next_cursors: dict[str, TablePruneCursors] | None = None,
    ) -> None:
        with self._housekeeping_lock:
            if did_prune:
                self._last_prune_at = now
                self._writes_since_prune = 0
                if next_cursors is not None:
                    self._prune_cursors = next_cursors
            else:
                self._writes_since_prune += 1

    def _prune_expired_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        now: datetime,
        max_rows_per_table: int | None,
        max_scan_per_table: int | None,
        use_progressive_cursors: bool = True,
    ) -> tuple[dict[str, int], dict[str, TablePruneCursors]]:
        cursors = self._snapshot_cursors() if use_progressive_cursors else {}
        c1, next_s = _prune_table_in_conn(
            conn,
            table="search_cache",
            pk_col="cache_key",
            now=now,
            max_rows=max_rows_per_table,
            max_scan=max_scan_per_table,
            start_cursors=cursors.get("search_cache", (None, None)),
        )
        c2, next_p = _prune_table_in_conn(
            conn,
            table="page_cache",
            pk_col="canonical_url",
            now=now,
            max_rows=max_rows_per_table,
            max_scan=max_scan_per_table,
            start_cursors=cursors.get("page_cache", (None, None)),
        )
        return (
            {"deleted_search_entries": c1, "deleted_page_entries": c2},
            {"search_cache": next_s, "page_cache": next_p},
        )

    # --- Layer 1: Search Query Cache ---

    def get_search(self, provider: str, query: str, max_results: int) -> list[SearchResult] | None:
        norm = normalize_query(query)
        key = _make_search_key(provider, norm, max_results)
        now = self._now()
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT results_json, expires_at FROM search_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            if _is_expired(row["expires_at"], now):
                conn.execute(
                    "DELETE FROM search_cache WHERE cache_key = ? AND expires_at = ?",
                    (key, row["expires_at"]),
                )
                return None
            conn.execute(
                "UPDATE search_cache SET hit_count = hit_count + 1 WHERE cache_key = ?",
                (key,),
            )
            items = json.loads(row["results_json"])
            return [SearchResult.model_validate(item) for item in items]

    def set_search(
        self,
        provider: str,
        query: str,
        max_results: int,
        results: list[SearchResult],
        ttl_hours: int | None = None,
    ) -> None:
        norm = normalize_query(query)
        key = _make_search_key(provider, norm, max_results)
        now = self._now()
        effective_ttl = self.ttl_hours if ttl_hours is None else ttl_hours
        exp = now + timedelta(hours=effective_ttl)
        payload = json.dumps([r.model_dump() for r in results])
        do_prune = self._should_auto_prune(now)
        next_cursors: dict[str, TablePruneCursors] | None = None
        with self.db.connect(immediate=do_prune) as conn:
            if do_prune:
                _, next_cursors = self._prune_expired_in_conn(
                    conn,
                    now=now,
                    max_rows_per_table=self.prune_batch_size,
                    max_scan_per_table=self.prune_scan_limit,
                    use_progressive_cursors=True,
                )
            conn.execute(
                """
                INSERT INTO search_cache (cache_key, provider, normalized_query, results_json, created_at, expires_at, hit_count)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(cache_key) DO UPDATE SET
                    results_json = excluded.results_json,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (key, provider.lower(), norm, payload, now.isoformat(), exp.isoformat()),
            )
        self._record_housekeeping_state(did_prune=do_prune, now=now, next_cursors=next_cursors)

    # --- Layer 2: Extracted Page Content Cache ---

    def get_page(self, url: str) -> dict[str, Any] | None:
        canon = canonicalize_url(url)
        key = f"{PAGE_CACHE_KEY_VERSION}::{canon}"
        now = self._now()
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT p.canonical_url, p.title, p.domain, p.authority_tier, p.published_date,
                       p.cleaned_text, p.word_count, p.expires_at,
                       m.date_provenance AS date_provenance
                FROM page_cache p
                LEFT JOIN page_cache_meta m ON m.canonical_url = p.canonical_url
                WHERE p.canonical_url = ?
                """,
                (key,),
            ).fetchone()
            if row is None:
                return None
            if _is_expired(row["expires_at"], now):
                conn.execute(
                    "DELETE FROM page_cache WHERE canonical_url = ? AND expires_at = ?",
                    (key, row["expires_at"]),
                )
                return None
            conn.execute(
                "UPDATE page_cache SET hit_count = hit_count + 1 WHERE canonical_url = ?",
                (key,),
            )
            result = dict(row)
            valid_date = normalize_date(result.get("published_date"), now=now)
            result["published_date"] = valid_date
            result["date_provenance"] = (
                coerce_date_provenance(result.get("date_provenance"))
                if valid_date is not None
                else "unknown"
            )
            result["cache_key"] = key
            result["canonical_url"] = canon
            return result

    def set_page(
        self,
        *,
        url: str,
        title: str,
        domain: str,
        authority_tier: AuthorityTier,
        cleaned_text: str,
        published_date: str | None = None,
        date_provenance: DateProvenance | None = None,
        ttl_hours: int | None = None,
    ) -> None:
        key = make_page_cache_key(url)
        now = self._now()
        valid_date = normalize_date(published_date, now=now)
        valid_provenance: DateProvenance = (
            coerce_date_provenance(date_provenance) if valid_date is not None else "unknown"
        )
        effective_ttl = self.ttl_hours if ttl_hours is None else ttl_hours
        exp = now + timedelta(hours=effective_ttl)
        word_count = len(cleaned_text.split())
        do_prune = self._should_auto_prune(now)
        next_cursors: dict[str, TablePruneCursors] | None = None
        with self.db.connect(immediate=do_prune) as conn:
            if do_prune:
                _, next_cursors = self._prune_expired_in_conn(
                    conn,
                    now=now,
                    max_rows_per_table=self.prune_batch_size,
                    max_scan_per_table=self.prune_scan_limit,
                    use_progressive_cursors=True,
                )
            conn.execute(
                """
                INSERT INTO page_cache (
                    canonical_url, title, domain, authority_tier, published_date,
                    cleaned_text, word_count, fetched_at, expires_at, hit_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(canonical_url) DO UPDATE SET
                    title = excluded.title,
                    domain = excluded.domain,
                    authority_tier = excluded.authority_tier,
                    published_date = excluded.published_date,
                    cleaned_text = excluded.cleaned_text,
                    word_count = excluded.word_count,
                    fetched_at = excluded.fetched_at,
                    expires_at = excluded.expires_at
                """,
                (
                    key,
                    title,
                    domain,
                    authority_tier.value,
                    valid_date,
                    cleaned_text,
                    word_count,
                    now.isoformat(),
                    exp.isoformat(),
                ),
            )
            conn.execute(
                """
                INSERT INTO page_cache_meta (canonical_url, date_provenance)
                VALUES (?, ?)
                ON CONFLICT(canonical_url) DO UPDATE SET
                    date_provenance = excluded.date_provenance
                """,
                (key, valid_provenance),
            )
        self._record_housekeeping_state(did_prune=do_prune, now=now, next_cursors=next_cursors)

    # --- Observability & Maintenance ---

    def stats(self) -> dict[str, Any]:
        with self.db.connect() as conn:
            s_row = conn.execute(
                "SELECT COUNT(*) AS entries, COALESCE(SUM(hit_count), 0) AS hits FROM search_cache"
            ).fetchone()
            p_row = conn.execute(
                "SELECT COUNT(*) AS entries, COALESCE(SUM(hit_count), 0) AS hits FROM page_cache"
            ).fetchone()
        return {
            "search_entries": int(s_row["entries"]),
            "search_cache_hits_saved": int(s_row["hits"]),
            "page_entries": int(p_row["entries"]),
            "page_cache_hits_saved": int(p_row["hits"]),
            "total_calls_saved": int(s_row["hits"]) + int(p_row["hits"]),
            "ttl_hours": self.ttl_hours,
        }

    def prune_expired(
        self,
        *,
        max_rows_per_table: int | None = None,
        max_scan_per_table: int | None = None,
    ) -> dict[str, int]:
        """Transactionally prune up to `max_rows_per_table` expired rows per cache table."""
        row_cap = self.prune_batch_size if max_rows_per_table is None else max(0, int(max_rows_per_table))
        scan_cap = (
            max(row_cap * 4, self.prune_scan_limit)
            if max_scan_per_table is None
            else max(0, int(max_scan_per_table))
        )
        if row_cap == 0 or scan_cap == 0:
            return {"deleted_search_entries": 0, "deleted_page_entries": 0}
        now = self._now()
        with self.db.connect(immediate=True) as conn:
            deleted, next_cursors = self._prune_expired_in_conn(
                conn,
                now=now,
                max_rows_per_table=row_cap,
                max_scan_per_table=scan_cap,
                use_progressive_cursors=True,
            )
        self._record_housekeeping_state(did_prune=True, now=now, next_cursors=next_cursors)
        return deleted

    def clear(self, *, expired_only: bool = False) -> dict[str, int]:
        now = self._now()
        with self.db.connect(immediate=True) as conn:
            if expired_only:
                deleted, _ = self._prune_expired_in_conn(
                    conn,
                    now=now,
                    max_rows_per_table=None,
                    max_scan_per_table=None,
                    use_progressive_cursors=False,
                )
            else:
                c1 = conn.execute("DELETE FROM search_cache").rowcount
                conn.execute("DELETE FROM page_cache_meta")
                c2 = conn.execute("DELETE FROM page_cache").rowcount
                deleted = {"deleted_search_entries": c1, "deleted_page_entries": c2}
        self._record_housekeeping_state(
            did_prune=True,
            now=now,
            next_cursors={"search_cache": (None, None), "page_cache": (None, None)},
        )
        return deleted
