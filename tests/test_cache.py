"""Unit tests for the SQLite 2-layer TTL cache (search results + extracted pages)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from evidentia.models.schemas import AuthorityTier, SearchResult
from evidentia.storage.cache import ResearchCache, canonicalize_url, normalize_query
from evidentia.storage.database import Database


def test_query_normalization_and_canonical_url() -> None:
    assert normalize_query("  Solid-State  Batteries?! ") == "solid-state batteries"
    assert canonicalize_url("HTTPS://Example.COM/path/to/page/#section") == "https://example.com/path/to/page"
    assert (
        canonicalize_url("https://example.com/article?b=2&utm_source=hn&a=1&fbclid=xyz#top")
        == "https://example.com/article?a=1&b=2"
    )


def test_search_cache_hit_miss_and_stats(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    cache = ResearchCache(db, ttl_hours=24)

    assert cache.get_search("tavily", "Solid state EV batteries", 3) is None

    hits = [
        SearchResult(
            title="Battery Breakthrough",
            url="https://arxiv.org/abs/2501.0001",
            snippet="Lab prototypes reach 400 Wh/kg.",
            provider="tavily",
        )
    ]
    cache.set_search("tavily", "Solid state EV batteries", 3, hits)

    # Different casing / punctuation should still hit cache!
    cached = cache.get_search("tavily", "  solid state EV batteries?! ", 3)
    assert cached is not None
    assert len(cached) == 1
    assert cached[0].title == "Battery Breakthrough"

    stats = cache.stats()
    assert stats["search_entries"] == 1
    assert stats["search_cache_hits_saved"] == 1


def test_page_cache_and_expiration(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    cache = ResearchCache(db, ttl_hours=24)

    url = "https://example.com/article/"
    cache.set_page(
        url=url,
        title="Test Article",
        domain="example.com",
        authority_tier=AuthorityTier.ESTABLISHED_MEDIA,
        cleaned_text="This is a clean extracted article body with useful data.",
    )

    cached = cache.get_page("https://example.com/article#top")
    assert cached is not None
    assert cached["word_count"] == 10

    # Force expiration in DB and confirm expired entry is evicted
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    with db.connect() as conn:
        conn.execute("UPDATE page_cache SET expires_at = ?", (past,))

    assert cache.get_page(url) is None


def test_search_cache_preserves_meaningful_punctuation(tmp_path: Path) -> None:
    cache = ResearchCache(Database(tmp_path / "test.db"))
    cpp = [SearchResult(title="C++", url="https://example.com/cpp", provider="tavily")]
    csharp = [SearchResult(title="C#", url="https://example.com/csharp", provider="tavily")]
    cache.set_search("tavily", "Learn C++", 3, cpp)
    assert cache.get_search("tavily", "Learn C#", 3) is None
    cache.set_search("tavily", "Learn C#", 3, csharp)
    assert cache.get_search("tavily", "Learn C++", 3) == cpp
    assert cache.get_search("tavily", "Learn C#", 3) == csharp


def test_page_refresh_updates_all_source_metadata(tmp_path: Path) -> None:
    cache = ResearchCache(Database(tmp_path / "test.db"))
    url = "https://example.com/article"
    cache.set_page(
        url=url, title="Old", domain="old.example.com",
        authority_tier=AuthorityTier.ESTABLISHED_MEDIA, cleaned_text="Original article.",
        published_date="2024-01-01",
    )
    cache.set_page(
        url=url, title="New", domain="example.com",
        authority_tier=AuthorityTier.GENERAL_WEB, cleaned_text="Updated article.",
        published_date="2026-01-01",
    )
    cached = cache.get_page(url)
    assert cached is not None
    assert cached["title"] == "New"
    assert cached["domain"] == "example.com"
    assert cached["authority_tier"] == AuthorityTier.GENERAL_WEB.value
    assert cached["published_date"] == "2026-01-01"


def test_saved_report_refresh_keeps_list_metadata_consistent(tmp_path: Path) -> None:
    from evidentia.api.demo_data import build_demo_report
    from evidentia.storage.trace_store import TraceStore

    store = TraceStore(Database(tmp_path / "test.db"))
    report = build_demo_report()
    store.save_report(report)
    updated = report.model_copy(update={
        "topic": "Updated topic", "depth": "quick", "created_at": "2026-12-01T12:00:00+00:00",
    })
    store.save_report(updated)
    row = store.list_runs(limit=1)[0]
    saved = store.get_report(report.run_id)
    assert saved is not None
    for field in ("topic", "depth", "created_at"):
        assert row[field] == getattr(saved, field)
