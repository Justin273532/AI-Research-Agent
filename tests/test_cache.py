"""Unit tests for the SQLite 2-layer TTL cache (search results + extracted pages)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from evidentia.models.schemas import AuthorityTier, SearchResult
from evidentia.retrieval.manager import RetrievalManager
from evidentia.storage.cache import (
    PAGE_CACHE_KEY_VERSION,
    ResearchCache,
    TRACKING_QUERY_PARAMS,
    canonicalize_url,
    make_page_cache_key,
    normalize_query,
)
from evidentia.storage.database import Database


def test_query_normalization_and_canonical_url() -> None:
    assert normalize_query("  Solid-State  Batteries?! ") == "solid-state batteries"
    # Equivalent scheme/host case, root empty path, fragment removal, and explicit tracking removal
    assert canonicalize_url("HTTPS://Example.COM/path/to/page/#section") == "https://example.com/path/to/page/"
    assert canonicalize_url("https://example.com") == "https://example.com/"
    assert canonicalize_url("https://example.com?a=1") == "https://example.com/?a=1"
    assert (
        canonicalize_url("https://example.com/article?b=2&utm_source=hn&a=1&fbclid=xyz#top")
        == "https://example.com/article?b=2&a=1"
    )
    assert (
        canonicalize_url("https://example.com/article?UTM_CAMPAIGN=spring&%67clid=123#frag")
        == "https://example.com/article"
    )
    assert canonicalize_url("HTTPS://[2001:DB8::1]:8443/Docs/#top") == "https://[2001:db8::1]:8443/Docs/"
    assert canonicalize_url("https://User:Pass@Example.COM/Docs") == "https://User:Pass@example.com/Docs"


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

    cached = cache.get_page("https://example.com/article/#top")
    assert cached is not None
    assert cached["word_count"] == 10
    assert cached["canonical_url"] == "https://example.com/article/"
    assert cached["cache_key"] == f"{PAGE_CACHE_KEY_VERSION}::https://example.com/article/"
    # Path without trailing slash is a distinct resource and must NOT hit `/article/`
    assert cache.get_page("https://example.com/article") is None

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


def test_distinct_path_query_and_origin_fixtures_never_collide(tmp_path: Path) -> None:
    cache = ResearchCache(Database(tmp_path / "distinct.db"), ttl_hours=24)

    distinct_urls = [
        # Origins: scheme, host, explicit port
        "https://example.com/resource",
        "http://example.com/resource",
        "https://www.example.com/resource",
        "https://example.com:443/resource",
        "https://example.com:8443/resource",
        # Path trailing slash and casing
        "https://example.com/resource/",
        "https://example.com/Resource",
        # Ordered and repeated query parameters
        "https://example.com/resource?a=1&b=2",
        "https://example.com/resource?b=2&a=1",
        "https://example.com/resource?tag=a&tag=b",
        "https://example.com/resource?tag=b&tag=a",
        "https://example.com/resource?filter=a&op=and&filter=b",
        "https://example.com/resource?filter=a&filter=b&op=and",
        # Blank query values vs absent query
        "https://example.com/resource?flag",
        "https://example.com/resource?flag=",
        "https://example.com/resource?a=&b=1",
        "https://example.com/resource?b=1",
        # Semantic non-tracking parameters previously over-stripped
        "https://example.com/resource?ref=account",
        "https://example.com/resource?ref=main",
        "https://example.com/resource?si=20",
        "https://example.com/resource?spm=42",
        "https://example.com/resource?ref_src=docs",
        "https://example.com/resource?utm_custom=keep",
    ]

    canonical_keys = [make_page_cache_key(u) for u in distinct_urls]
    assert len(set(canonical_keys)) == len(distinct_urls)

    for idx, url in enumerate(distinct_urls):
        cache.set_page(
            url=url,
            title=f"Page {idx}",
            domain="example.com",
            authority_tier=AuthorityTier.GENERAL_WEB,
            cleaned_text=f"Unique body content number {idx}.",
        )

    for idx, url in enumerate(distinct_urls):
        cached = cache.get_page(url)
        assert cached is not None, f"Missing cached entry for {url}"
        assert cached["title"] == f"Page {idx}"
        assert cached["cleaned_text"] == f"Unique body content number {idx}."


def test_reproducibly_equivalent_urls_share_versioned_cache_entry(tmp_path: Path) -> None:
    cache = ResearchCache(Database(tmp_path / "equiv.db"), ttl_hours=24)

    base = "https://example.com/report?ref=account&tag=b&tag=a"
    cache.set_page(
        url=base,
        title="Report",
        domain="example.com",
        authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
        cleaned_text="Verified page body for equivalent URL lookups.",
    )

    equivalents = [
        "HTTPS://Example.COM/report?ref=account&tag=b&tag=a",
        "https://example.com/report?ref=account&utm_source=hn&tag=b&fbclid=abc&tag=a#findings",
        "  https://example.com/report?gclid=1&ref=account&tag=b&tag=a&msclkid=2  ",
    ]
    for param in sorted(TRACKING_QUERY_PARAMS):
        equivalents.append(f"https://example.com/report?ref=account&{param}=track&tag=b&tag=a")

    for eq_url in equivalents:
        assert canonicalize_url(eq_url) == base
        hit = cache.get_page(eq_url)
        assert hit is not None
        assert hit["cleaned_text"] == "Verified page body for equivalent URL lookups."

    stats = cache.stats()
    assert stats["page_entries"] == 1
    assert stats["page_cache_hits_saved"] == len(equivalents)

    # Refreshing via an equivalent tracking/fragment URL updates the same v2 entry metadata
    cache.set_page(
        url="HTTPS://Example.COM/report?ref=account&utm_medium=email&tag=b&tag=a#updated",
        title="Updated Report",
        domain="example.com",
        authority_tier=AuthorityTier.ESTABLISHED_MEDIA,
        cleaned_text="Refreshed verified content.",
        published_date="2026-03-01",
    )
    refreshed = cache.get_page(base)
    assert refreshed is not None
    assert refreshed["title"] == "Updated Report"
    assert refreshed["authority_tier"] == AuthorityTier.ESTABLISHED_MEDIA.value
    assert refreshed["published_date"] == "2026-03-01"
    assert refreshed["cleaned_text"] == "Refreshed verified content."
    assert cache.stats()["page_entries"] == 1


def test_versioned_page_cache_ignores_ambiguous_legacy_keys_non_destructively(tmp_path: Path) -> None:
    db = Database(tmp_path / "legacy.db")
    cache = ResearchCache(db, ttl_hours=24)

    future = (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat()
    now_iso = datetime.now(timezone.utc).isoformat()
    legacy_key = "https://example.com/article"
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO page_cache (
                canonical_url, title, domain, authority_tier, published_date,
                cleaned_text, word_count, fetched_at, expires_at, hit_count
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                legacy_key,
                "Ambiguous Legacy Entry",
                "example.com",
                AuthorityTier.GENERAL_WEB.value,
                "2024-01-01",
                "Legacy body that could have come from /article/ or ?ref=account.",
                11,
                now_iso,
                future,
            ),
        )

    # New v2 lookups must NOT read unversioned legacy rows
    assert cache.get_page("https://example.com/article") is None

    # Legacy row must remain untouched (no destructive migration on read/startup)
    with db.connect() as conn:
        legacy_row = conn.execute(
            "SELECT title FROM page_cache WHERE canonical_url = ?",
            (legacy_key,),
        ).fetchone()
    assert legacy_row is not None
    assert legacy_row["title"] == "Ambiguous Legacy Entry"

    # Writing via v2 stores under the versioned key without touching legacy rows
    cache.set_page(
        url="https://example.com/article",
        title="Fresh v2 Entry",
        domain="example.com",
        authority_tier=AuthorityTier.ESTABLISHED_MEDIA,
        cleaned_text="Fresh unambiguous article content.",
        published_date="2026-02-01",
    )
    fresh = cache.get_page("https://example.com/article#summary")
    assert fresh is not None
    assert fresh["title"] == "Fresh v2 Entry"
    assert fresh["cache_key"] == f"{PAGE_CACHE_KEY_VERSION}::https://example.com/article"

    # Expiring the legacy row allows expired_only cleanup to remove it while preserving v2
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    with db.connect() as conn:
        conn.execute("UPDATE page_cache SET expires_at = ? WHERE canonical_url = ?", (past, legacy_key))
    cleared = cache.clear(expired_only=True)
    assert cleared["deleted_page_entries"] == 1
    assert cache.get_page("https://example.com/article") is not None


async def test_hydrate_sources_preserves_distinct_resource_identities(tmp_path: Path) -> None:
    cache = ResearchCache(Database(tmp_path / "hydrate.db"), ttl_hours=24)
    manager = RetrievalManager(cache=cache, connectors={})
    long_body = "Detailed technical documentation content " * 10

    hits = [
        SearchResult(title="No Slash", url="https://example.com/docs", raw_content=long_body + "A", provider="tavily"),
        SearchResult(title="With Slash", url="https://example.com/docs/", raw_content=long_body + "B", provider="tavily"),
        SearchResult(title="Ref V1", url="https://example.com/docs?ref=v1", raw_content=long_body + "C", provider="tavily"),
        # Equivalent to Ref V1 (host case, explicit tracking param, fragment) -> deduplicated
        SearchResult(
            title="Ref V1 Dup",
            url="HTTPS://Example.COM/docs?ref=v1&utm_source=hn#section",
            raw_content=long_body + "D",
            provider="tavily",
        ),
    ]

    docs, cache_hits = await manager.hydrate_sources(hits, max_sources=10, use_cache=True)
    assert cache_hits == 0
    assert [d.title for d in docs] == ["No Slash", "With Slash", "Ref V1"]
    assert cache.get_page("https://example.com/docs")["cleaned_text"].endswith("A")
    assert cache.get_page("https://example.com/docs/")["cleaned_text"].endswith("B")
    assert cache.get_page("https://example.com/docs?ref=v1")["cleaned_text"].endswith("C")


async def test_empty_query_segments_and_delimiter_stay_distinct_in_cache_and_hydration(
    tmp_path: Path, monkeypatch
) -> None:
    import httpx
    from evidentia.retrieval.extractor import FetchedPage

    distinct_query_targets = [
        "https://example.com/path",
        "https://example.com/path?",
        "https://example.com/path?&",
        "https://example.com/path?&&",
        "https://example.com/path?a=1&b=2",
        "https://example.com/path?a=1&&b=2",
        "https://example.com/path?&a=1&b=2",
        "https://example.com/path?a=1&b=2&",
    ]

    # Confirm HTTPX itself sends 8 distinct request targets and our cache keys stay 1:1 distinct
    raw_targets = [httpx.Request("GET", u).url.raw_path for u in distinct_query_targets]
    assert len(set(raw_targets)) == 8
    assert len({make_page_cache_key(u) for u in distinct_query_targets}) == 8

    # Fragment `?` must not create a query, explicit `?` keeps `?`, and tracking-only drops `?`
    assert canonicalize_url("https://example.com/path?#frag") == "https://example.com/path?"
    assert canonicalize_url("https://example.com/path#frag?notquery") == "https://example.com/path"
    assert canonicalize_url("https://example.com/path?utm_source=hn") == "https://example.com/path"
    assert canonicalize_url("https://example.com/path?a=1&&utm_source=hn&b=2") == "https://example.com/path?a=1&&b=2"
    assert canonicalize_url("https://example.com/path?&a=1&utm_source=hn") == "https://example.com/path?&a=1"
    assert canonicalize_url("https://example.com/path?a=1&utm_source=hn&") == "https://example.com/path?a=1&"

    # End-to-end hydration: 8 distinct targets must trigger 8 separate fetches and cache 8 bodies
    fetched_urls: list[str] = []

    async def _fake_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        fetched_urls.append(url)
        idx = distinct_query_targets.index(url)
        return FetchedPage(
            text=f"Distinct extracted page payload number {idx} for {url} " + ("content " * 25),
            published_date="2026-01-01",
        )

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _fake_fetch)

    cache = ResearchCache(Database(tmp_path / "empty_segments.db"), ttl_hours=24)
    manager = RetrievalManager(cache=cache, connectors={})
    hits = [
        SearchResult(title=f"Target {i}", url=u, snippet="short", provider="tavily")
        for i, u in enumerate(distinct_query_targets)
    ]

    docs_first, hits_first = await manager.hydrate_sources(hits, max_sources=10, use_cache=True)
    assert hits_first == 0
    assert len(fetched_urls) == 8
    assert [d.url for d in docs_first] == distinct_query_targets
    for i, doc in enumerate(docs_first):
        assert f"payload number {i} for {distinct_query_targets[i]}" in doc.full_text

    # Second hydration must serve all 8 from cache with zero additional fetches and no cross-contamination
    fetched_urls.clear()
    docs_second, hits_second = await manager.hydrate_sources(hits, max_sources=10, use_cache=True)
    assert hits_second == 8
    assert fetched_urls == []
    for i, doc in enumerate(docs_second):
        assert doc.from_cache is True
        assert f"payload number {i} for {distinct_query_targets[i]}" in doc.full_text
