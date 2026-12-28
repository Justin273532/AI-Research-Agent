"""Two-layer TTL cache (Search Queries + Extracted Page Content) backed by SQLite.

Reduces repeated API calls dramatically, keeping EVIDENTIA comfortably inside $0 free tiers.

Cache key contract & legacy policy:
- Search keys use `SEARCH_CACHE_KEY_VERSION` (`v3::...` SHA-256), isolating lookups from
  older `v2` rows that could hold pre-provenance Wikipedia extracts in `raw_content`.
- Page keys use `PAGE_CACHE_KEY_VERSION` (`v3::<canonical_url>`), where `<canonical_url>`
  applies conservative resource normalization (scheme/host case, empty root path -> `/`,
  fragment stripping, and removal of explicitly supported ad/campaign tracking parameters)
  while preserving distinct origins (scheme, host, explicit port), path slashes/casing,
  and ordered/repeated/blank query parameters.
- Legacy unversioned and `v2` cache rows are never read by `v3` lookups and are never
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
from typing import Any
from urllib.parse import unquote_plus, urlsplit, urlunsplit

from evidentia.models.schemas import AuthorityTier, SearchResult
from evidentia.storage.database import Database

SEARCH_CACHE_KEY_VERSION = "v3"
PAGE_CACHE_KEY_VERSION = "v3"

# Bounded proactive cache expiry housekeeping defaults (no background polling thread).
DEFAULT_PRUNE_BATCH_SIZE = 100
DEFAULT_PRUNE_SCAN_LIMIT = 500
DEFAULT_PRUNE_INTERVAL_SECONDS = 300.0
DEFAULT_PRUNE_WRITE_THRESHOLD = 25
_SQLITE_DELETE_CHUNK = 250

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
) -> int:
    """Delete expired rows from one cache table inside the active transaction using bounded chunks."""
    if (table, pk_col) not in {("search_cache", "cache_key"), ("page_cache", "canonical_url")}:
        raise ValueError(f"Unsupported cache table: {table}.{pk_col}")
    if max_rows is not None and max_rows <= 0:
        return 0
    if max_scan is not None and max_scan <= 0:
        return 0

    # Any valid ISO-8601 timestamp with offset up to UTC+14:00 that is <= `now` sorts <= `now + 15h`.
    upper_iso = (now + timedelta(hours=15)).isoformat()
    deleted = 0
    scanned = 0
    cursor: tuple[str, str] | None = None

    while True:
        if max_rows is not None and deleted >= max_rows:
            break
        if max_scan is not None and scanned >= max_scan:
            break

        limit = _SQLITE_DELETE_CHUNK
        if max_scan is not None:
            limit = min(limit, max_scan - scanned)
        if limit <= 0:
            break

        if cursor is None:
            rows = conn.execute(
                f"""
                SELECT {pk_col}, expires_at
                FROM {table}
                WHERE (expires_at <= ? OR expires_at NOT GLOB '[0-9][0-9][0-9][0-9]-[0-1][0-9]-[0-3][0-9]T*')
                ORDER BY expires_at ASC, {pk_col} ASC
                LIMIT ?
                """,
                (upper_iso, limit),
            ).fetchall()
        else:
            last_exp, last_pk = cursor
            rows = conn.execute(
                f"""
                SELECT {pk_col}, expires_at
                FROM {table}
                WHERE (expires_at <= ? OR expires_at NOT GLOB '[0-9][0-9][0-9][0-9]-[0-1][0-9]-[0-3][0-9]T*')
                  AND (expires_at > ? OR (expires_at = ? AND {pk_col} > ?))
                ORDER BY expires_at ASC, {pk_col} ASC
                LIMIT ?
                """,
                (upper_iso, last_exp, last_exp, last_pk, limit),
            ).fetchall()

        if not rows:
            break

        scanned += len(rows)
        cursor = (str(rows[-1]["expires_at"]), str(rows[-1][pk_col]))
        expired_pks = [str(r[pk_col]) for r in rows if _is_expired(r["expires_at"], now)]
        if max_rows is not None:
            expired_pks = expired_pks[: max_rows - deleted]

        if expired_pks:
            placeholders = ",".join("?" for _ in expired_pks)
            res = conn.execute(
                f"DELETE FROM {table} WHERE {pk_col} IN ({placeholders})",
                expired_pks,
            )
            deleted += res.rowcount

        if len(rows) < limit:
            break

    return deleted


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
        self._last_prune_at: datetime | None = None
        self._writes_since_prune: int = 0

    def _now(self) -> datetime:
        return _normalize_utc(self._clock())

    def _should_auto_prune(self, now: datetime) -> bool:
        if not self.auto_prune:
            return False
        if self._last_prune_at is None:
            return True
        if self._writes_since_prune + 1 >= self.prune_write_threshold:
            return True
        return (now - self._last_prune_at).total_seconds() >= self.prune_interval_seconds

    def _prune_expired_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        now: datetime,
        max_rows_per_table: int | None,
        max_scan_per_table: int | None,
    ) -> dict[str, int]:
        c1 = _prune_table_in_conn(
            conn,
            table="search_cache",
            pk_col="cache_key",
            now=now,
            max_rows=max_rows_per_table,
            max_scan=max_scan_per_table,
        )
        c2 = _prune_table_in_conn(
            conn,
            table="page_cache",
            pk_col="canonical_url",
            now=now,
            max_rows=max_rows_per_table,
            max_scan=max_scan_per_table,
        )
        return {"deleted_search_entries": c1, "deleted_page_entries": c2}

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
                conn.execute("DELETE FROM search_cache WHERE cache_key = ?", (key,))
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
        with self.db.connect() as conn:
            if do_prune:
                self._prune_expired_in_conn(
                    conn,
                    now=now,
                    max_rows_per_table=self.prune_batch_size,
                    max_scan_per_table=self.prune_scan_limit,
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
        if do_prune:
            self._last_prune_at = now
            self._writes_since_prune = 0
        else:
            self._writes_since_prune += 1

    # --- Layer 2: Extracted Page Content Cache ---

    def get_page(self, url: str) -> dict[str, Any] | None:
        canon = canonicalize_url(url)
        key = f"{PAGE_CACHE_KEY_VERSION}::{canon}"
        now = self._now()
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT canonical_url, title, domain, authority_tier, published_date,
                       cleaned_text, word_count, expires_at
                FROM page_cache WHERE canonical_url = ?
                """,
                (key,),
            ).fetchone()
            if row is None:
                return None
            if _is_expired(row["expires_at"], now):
                conn.execute("DELETE FROM page_cache WHERE canonical_url = ?", (key,))
                return None
            conn.execute(
                "UPDATE page_cache SET hit_count = hit_count + 1 WHERE canonical_url = ?",
                (key,),
            )
            result = dict(row)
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
        ttl_hours: int | None = None,
    ) -> None:
        key = make_page_cache_key(url)
        now = self._now()
        effective_ttl = self.ttl_hours if ttl_hours is None else ttl_hours
        exp = now + timedelta(hours=effective_ttl)
        word_count = len(cleaned_text.split())
        do_prune = self._should_auto_prune(now)
        with self.db.connect() as conn:
            if do_prune:
                self._prune_expired_in_conn(
                    conn,
                    now=now,
                    max_rows_per_table=self.prune_batch_size,
                    max_scan_per_table=self.prune_scan_limit,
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
                    published_date,
                    cleaned_text,
                    word_count,
                    now.isoformat(),
                    exp.isoformat(),
                ),
            )
        if do_prune:
            self._last_prune_at = now
            self._writes_since_prune = 0
        else:
            self._writes_since_prune += 1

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
        with self.db.connect() as conn:
            deleted = self._prune_expired_in_conn(
                conn,
                now=now,
                max_rows_per_table=row_cap,
                max_scan_per_table=scan_cap,
            )
        self._last_prune_at = now
        self._writes_since_prune = 0
        return deleted

    def clear(self, *, expired_only: bool = False) -> dict[str, int]:
        now = self._now()
        with self.db.connect() as conn:
            if expired_only:
                deleted = self._prune_expired_in_conn(
                    conn,
                    now=now,
                    max_rows_per_table=None,
                    max_scan_per_table=None,
                )
            else:
                c1 = conn.execute("DELETE FROM search_cache").rowcount
                c2 = conn.execute("DELETE FROM page_cache").rowcount
                deleted = {"deleted_search_entries": c1, "deleted_page_entries": c2}
        self._last_prune_at = now
        self._writes_since_prune = 0
        return deleted
