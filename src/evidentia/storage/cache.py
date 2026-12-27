"""Two-layer TTL cache (Search Queries + Extracted Page Content) backed by SQLite.

Reduces repeated API calls dramatically, keeping EVIDENTIA comfortably inside $0 free tiers.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from evidentia.models.schemas import AuthorityTier, SearchResult
from evidentia.storage.database import Database

TRACKING_QUERY_PARAMS = frozenset({
    "fbclid",
    "gclid",
    "dclid",
    "msclkid",
    "mc_cid",
    "mc_eid",
    "ref",
    "ref_src",
    "si",
    "igshid",
    "spm",
})


def normalize_query(query: str) -> str:
    """Normalize search queries so minor casing/whitespace differences still hit cache."""
    # Keep semantic symbols and search operators (e.g. C++ and C# are different).
    cleaned = query.strip().lower().rstrip("?!")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def canonicalize_url(url: str) -> str:
    """Strip fragments, tracking query params, and trailing slashes for reliable deduplication."""
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/") or "/"
    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_QUERY_PARAMS
    ]
    filtered_params.sort()
    clean_query = urlencode(filtered_params, doseq=True)
    return urlunsplit((parts.scheme.lower() or "https", parts.netloc.lower(), path, clean_query, ""))


def _make_search_key(provider: str, normalized_query: str, max_results: int) -> str:
    # Version the key: old normalized queries could have collided across meanings.
    raw = f"v2::{provider.lower()}::{normalized_query}::{max_results}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _is_expired(expires_at_iso: str) -> bool:
    try:
        exp = datetime.fromisoformat(expires_at_iso)
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        return _utc_now() >= exp
    except ValueError:
        return True


class ResearchCache:
    """Persistent SQLite cache for search API responses and scraped page contents."""

    def __init__(self, db: Database, ttl_hours: int = 72) -> None:
        self.db = db
        self.ttl_hours = ttl_hours

    # --- Layer 1: Search Query Cache ---

    def get_search(self, provider: str, query: str, max_results: int) -> list[SearchResult] | None:
        norm = normalize_query(query)
        key = _make_search_key(provider, norm, max_results)
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT results_json, expires_at FROM search_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            if _is_expired(row["expires_at"]):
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
        now = _utc_now()
        exp = now + timedelta(hours=ttl_hours or self.ttl_hours)
        payload = json.dumps([r.model_dump() for r in results])
        with self.db.connect() as conn:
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

    # --- Layer 2: Extracted Page Content Cache ---

    def get_page(self, url: str) -> dict[str, Any] | None:
        canon = canonicalize_url(url)
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT canonical_url, title, domain, authority_tier, published_date,
                       cleaned_text, word_count, expires_at
                FROM page_cache WHERE canonical_url = ?
                """,
                (canon,),
            ).fetchone()
            if row is None:
                return None
            if _is_expired(row["expires_at"]):
                conn.execute("DELETE FROM page_cache WHERE canonical_url = ?", (canon,))
                return None
            conn.execute(
                "UPDATE page_cache SET hit_count = hit_count + 1 WHERE canonical_url = ?",
                (canon,),
            )
            return dict(row)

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
        canon = canonicalize_url(url)
        now = _utc_now()
        exp = now + timedelta(hours=ttl_hours or self.ttl_hours)
        word_count = len(cleaned_text.split())
        with self.db.connect() as conn:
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
                    canon,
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

    def clear(self, *, expired_only: bool = False) -> dict[str, int]:
        now_iso = _utc_now().isoformat()
        with self.db.connect() as conn:
            if expired_only:
                c1 = conn.execute("DELETE FROM search_cache WHERE expires_at <= ?", (now_iso,)).rowcount
                c2 = conn.execute("DELETE FROM page_cache WHERE expires_at <= ?", (now_iso,)).rowcount
            else:
                c1 = conn.execute("DELETE FROM search_cache").rowcount
                c2 = conn.execute("DELETE FROM page_cache").rowcount
        return {"deleted_search_entries": c1, "deleted_page_entries": c2}
