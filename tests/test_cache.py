"""Unit tests for the SQLite 2-layer TTL cache (search results + extracted pages)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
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


def test_deterministic_clock_boundary_and_mixed_timezone_expiry_pruning(tmp_path: Path) -> None:
    db = Database(tmp_path / "clock_boundary.db")
    current_time = [datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)]
    cache = ResearchCache(db, ttl_hours=24, clock=lambda: current_time[0], auto_prune=False)

    t0 = current_time[0]
    created_iso = (t0 - timedelta(hours=1)).isoformat()
    sample_results = json.dumps([
        SearchResult(title="Hit", url="https://example.org/hit", provider="tavily").model_dump()
    ])

    boundary_cases = [
        # (suffix, expires_at_iso, expected_expired_at_t0)
        ("minus_1us", (t0 - timedelta(microseconds=1)).isoformat(), True),
        ("exact_t0", t0.isoformat(), True),
        ("plus_1us", (t0 + timedelta(microseconds=1)).isoformat(), False),
        ("offset_plus2_exact", "2026-06-01T14:00:00+02:00", True),
        ("offset_plus2_future", "2026-06-01T14:00:01+02:00", False),
        ("z_suffix_exact", "2026-06-01T12:00:00Z", True),
        ("z_suffix_future", "2026-06-01T12:00:01Z", False),
        ("naive_exact", "2026-06-01T12:00:00", True),
        ("corrupt_numeric_prefix", "2026-99-99-corrupt", True),
        ("corrupt_alpha", "not-a-timestamp", True),
        ("corrupt_low", "0000-00-00-corrupt", True),
    ]

    with db.connect() as conn:
        for suffix, exp_iso, _ in boundary_cases:
            conn.execute(
                """
                INSERT INTO search_cache (cache_key, provider, normalized_query, results_json, created_at, expires_at, hit_count)
                VALUES (?, 'tavily', ?, ?, ?, ?, 3)
                """,
                (f"sk_{suffix}", f"q_{suffix}", sample_results, created_iso, exp_iso),
            )
            conn.execute(
                """
                INSERT INTO page_cache (
                    canonical_url, title, domain, authority_tier, published_date,
                    cleaned_text, word_count, fetched_at, expires_at, hit_count
                )
                VALUES (?, ?, 'example.org', ?, '2026-01-01', 'Valid page content body.', 4, ?, ?, 5)
                """,
                (f"{PAGE_CACHE_KEY_VERSION}::https://example.org/{suffix}", f"Title {suffix}", AuthorityTier.GENERAL_WEB.value, created_iso, exp_iso),
            )

    expected_expired = sum(1 for _, _, is_exp in boundary_cases if is_exp)
    expected_valid = len(boundary_cases) - expected_expired

    first = cache.prune_expired(max_rows_per_table=100)
    assert first == {"deleted_search_entries": expected_expired, "deleted_page_entries": expected_expired}

    # Repeated cleanup at same clock is idempotent and preserves valid rows + metadata/hit_count
    second = cache.prune_expired(max_rows_per_table=100)
    assert second == {"deleted_search_entries": 0, "deleted_page_entries": 0}

    stats = cache.stats()
    assert stats["search_entries"] == expected_valid
    assert stats["page_entries"] == expected_valid
    assert stats["search_cache_hits_saved"] == expected_valid * 3
    assert stats["page_cache_hits_saved"] == expected_valid * 5

    # Advancing deterministic clock by 2 seconds expires the remaining +1us and +1s rows
    current_time[0] = t0 + timedelta(seconds=2)
    third = cache.prune_expired(max_rows_per_table=100)
    assert third == {"deleted_search_entries": expected_valid, "deleted_page_entries": expected_valid}
    assert cache.stats()["search_entries"] == 0
    assert cache.stats()["page_entries"] == 0


def test_bounded_pruning_and_amortized_write_housekeeping_under_populated_cache(tmp_path: Path) -> None:
    db = Database(tmp_path / "bounded_cache.db")
    current_time = [datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)]
    t0 = current_time[0]
    expired_iso = (t0 - timedelta(hours=2)).isoformat()
    valid_iso = (t0 + timedelta(hours=12)).isoformat()
    created_iso = (t0 - timedelta(hours=3)).isoformat()
    sample_results = json.dumps([
        SearchResult(title="Hit", url="https://example.org/h", provider="tavily").model_dump()
    ])

    def _seed_rows(expired_count: int, valid_count: int, prefix: str) -> None:
        with db.connect() as conn:
            for i in range(expired_count):
                conn.execute(
                    "INSERT INTO search_cache VALUES (?, 'tavily', ?, ?, ?, ?, 0)",
                    (f"{prefix}_es_{i:04d}", f"q_{i}", sample_results, created_iso, expired_iso),
                )
                conn.execute(
                    "INSERT INTO page_cache VALUES (?, 'Old', 'example.org', ?, NULL, 'Expired text.', 2, ?, ?, 0)",
                    (f"{PAGE_CACHE_KEY_VERSION}::https://example.org/{prefix}/exp/{i:04d}", AuthorityTier.GENERAL_WEB.value, created_iso, expired_iso),
                )
            for i in range(valid_count):
                conn.execute(
                    "INSERT INTO search_cache VALUES (?, 'tavily', ?, ?, ?, ?, 2)",
                    (f"{prefix}_vs_{i:04d}", f"vq_{i}", sample_results, created_iso, valid_iso),
                )
                conn.execute(
                    "INSERT INTO page_cache VALUES (?, 'Fresh', 'example.org', ?, NULL, 'Fresh text.', 2, ?, ?, 2)",
                    (f"{PAGE_CACHE_KEY_VERSION}::https://example.org/{prefix}/val/{i:04d}", AuthorityTier.GENERAL_WEB.value, created_iso, valid_iso),
                )

    _seed_rows(expired_count=350, valid_count=20, prefix="p1")
    cache = ResearchCache(db, ttl_hours=24, clock=lambda: current_time[0], auto_prune=False)

    # Single bounded pass removes at most max_rows_per_table rows per table
    pass1 = cache.prune_expired(max_rows_per_table=100)
    assert pass1 == {"deleted_search_entries": 100, "deleted_page_entries": 100}
    assert cache.stats()["search_entries"] == 270
    assert cache.stats()["page_entries"] == 270

    # Explicit clear(expired_only=True) drains remaining 250 expired rows while keeping all 20 valid rows
    drained = cache.clear(expired_only=True)
    assert drained == {"deleted_search_entries": 250, "deleted_page_entries": 250}
    assert cache.stats()["search_entries"] == 20
    assert cache.stats()["page_entries"] == 20

    # Amortized proactive housekeeping on writes: bounded batch, throttled by interval and write threshold
    _seed_rows(expired_count=60, valid_count=0, prefix="p2")
    auto_cache = ResearchCache(
        db,
        ttl_hours=24,
        clock=lambda: current_time[0],
        auto_prune=True,
        prune_batch_size=20,
        prune_interval_seconds=300.0,
        prune_write_threshold=5,
    )
    # First write runs 1 bounded prune pass (removes 20 of 60 expired per table; +1 fresh page written)
    auto_cache.set_page(
        url="https://example.org/live/1",
        title="Live 1",
        domain="example.org",
        authority_tier=AuthorityTier.GENERAL_WEB,
        cleaned_text="Fresh live page content number one.",
    )
    assert auto_cache.stats()["search_entries"] == 60  # 20 valid + 40 remaining expired
    assert auto_cache.stats()["page_entries"] == 61    # 20 valid + 40 remaining expired + 1 live

    # Next 3 writes within interval & below write threshold do NOT trigger extra pruning
    for n in range(2, 5):
        auto_cache.set_page(
            url=f"https://example.org/live/{n}",
            title=f"Live {n}",
            domain="example.org",
            authority_tier=AuthorityTier.GENERAL_WEB,
            cleaned_text=f"Fresh live page content number {n}.",
        )
    assert auto_cache.stats()["search_entries"] == 60

    # Advancing clock past prune_interval_seconds triggers next bounded batch of 20
    current_time[0] = t0 + timedelta(seconds=301)
    auto_cache.set_page(
        url="https://example.org/live/5",
        title="Live 5",
        domain="example.org",
        authority_tier=AuthorityTier.GENERAL_WEB,
        cleaned_text="Fresh live page content number five.",
    )
    assert auto_cache.stats()["search_entries"] == 40  # 20 valid + 20 remaining expired

    # Hitting write threshold (5 writes at same timestamp) drains final 20 expired rows
    for n in range(6, 11):
        auto_cache.set_page(
            url=f"https://example.org/live/{n}",
            title=f"Live {n}",
            domain="example.org",
            authority_tier=AuthorityTier.GENERAL_WEB,
            cleaned_text=f"Fresh live page content number {n}.",
        )
    assert auto_cache.stats()["search_entries"] == 20  # only valid search rows remain


def test_cache_pruning_rolls_back_atomically_and_preserves_history_tables(
    tmp_path: Path, monkeypatch
) -> None:
    import pytest
    from evidentia.api.demo_data import build_demo_report
    from evidentia.models.schemas import EvalSuiteReport
    import evidentia.storage.cache as cache_mod
    from evidentia.storage.trace_store import TraceStore

    db = Database(tmp_path / "atomic_history.db")
    store = TraceStore(db)
    demo = build_demo_report()
    store.save_report(demo)
    eval_report = EvalSuiteReport(
        eval_id="eval_keep01",
        suite_name="Smoke",
        average_composite_score=90.0,
        average_fact_recall=0.9,
        average_citation_integrity=1.0,
        contradiction_accuracy=1.0,
        results=[],
    )
    store.save_eval_report(eval_report)

    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    cache = ResearchCache(db, ttl_hours=24, clock=lambda: t0, auto_prune=False)
    cache.set_search("tavily", "expired query", 3, [SearchResult(title="A", url="https://example.org/a", provider="tavily")])
    cache.set_page(
        url="https://example.org/a",
        title="Expired Page",
        domain="example.org",
        authority_tier=AuthorityTier.GENERAL_WEB,
        cleaned_text="Expired body content.",
    )
    past = (t0 - timedelta(hours=1)).isoformat()
    with db.connect() as conn:
        conn.execute("UPDATE search_cache SET expires_at = ?", (past,))
        conn.execute("UPDATE page_cache SET expires_at = ?", (past,))

    # Simulate failure on second table inside prune_expired: search_cache delete must roll back atomically
    orig_prune_table = cache_mod._prune_table_in_conn

    def _fail_on_page_table(conn, **kwargs):
        if kwargs.get("table") == "page_cache":
            raise RuntimeError("Simulated mid-prune storage failure")
        return orig_prune_table(conn, **kwargs)

    monkeypatch.setattr(cache_mod, "_prune_table_in_conn", _fail_on_page_table)
    with pytest.raises(RuntimeError, match="Simulated mid-prune storage failure"):
        cache.prune_expired()

    assert cache.stats()["search_entries"] == 1
    assert cache.stats()["page_entries"] == 1
    assert cache._last_prune_at is None

    # Restore normal pruning and clear: cache rows are pruned, history tables stay 100% intact
    monkeypatch.setattr(cache_mod, "_prune_table_in_conn", orig_prune_table)
    assert cache.prune_expired() == {"deleted_search_entries": 1, "deleted_page_entries": 1}
    cache.clear(expired_only=False)

    assert store.get_report(demo.run_id) is not None
    assert len(store.get_report(demo.run_id).steps) == len(demo.steps)
    assert len(store.list_eval_runs()) == 1
    assert store.list_eval_runs()[0].eval_id == "eval_keep01"


def test_pruning_never_deletes_concurrently_refreshed_cache_entry(tmp_path: Path) -> None:
    import sqlite3
    import pytest
    from evidentia.storage.cache import _prune_table_in_conn

    db = Database(tmp_path / "race.db")
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    expired_iso = (t0 - timedelta(hours=1)).isoformat()
    fresh_iso = (t0 + timedelta(hours=24)).isoformat()
    created_iso = (t0 - timedelta(hours=2)).isoformat()

    key_refreshed = f"{PAGE_CACHE_KEY_VERSION}::https://example.org/refreshed"
    key_expired = f"{PAGE_CACHE_KEY_VERSION}::https://example.org/still-expired"
    with db.connect() as conn:
        for k in (key_refreshed, key_expired):
            conn.execute(
                "INSERT INTO page_cache VALUES (?, 'Old', 'example.org', ?, NULL, 'Old body.', 2, ?, ?, 0)",
                (k, AuthorityTier.GENERAL_WEB.value, created_iso, expired_iso),
            )

    # 1. Verify conditional DELETE: even if another connection refreshes `key_refreshed` after
    #    SELECT and before DELETE, conditional DELETE on (pk, expires_at) deletes ONLY `key_expired`.
    class _InterleavingConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def execute(self, sql: str, params=()):
            return self._inner.execute(sql, params)

        def executemany(self, sql: str, seq):
            # Simulate concurrent writer refreshing `key_refreshed` right before prune executes DELETE
            other = sqlite3.connect(db.db_path, timeout=5.0, isolation_level=None)
            try:
                other.execute(
                    "UPDATE page_cache SET title = 'Refreshed', cleaned_text = 'Fresh body.', expires_at = ? WHERE canonical_url = ?",
                    (fresh_iso, key_refreshed),
                )
            finally:
                other.close()
            return self._inner.executemany(sql, seq)

    raw_conn = sqlite3.connect(db.db_path, timeout=5.0)
    raw_conn.row_factory = sqlite3.Row
    try:
        deleted, _ = _prune_table_in_conn(
            _InterleavingConn(raw_conn),  # type: ignore[arg-type]
            table="page_cache",
            pk_col="canonical_url",
            now=t0,
            max_rows=10,
            max_scan=10,
        )
        raw_conn.commit()
    finally:
        raw_conn.close()

    assert deleted == 1
    cache = ResearchCache(db, ttl_hours=24, clock=lambda: t0, auto_prune=False)
    kept = cache.get_page("https://example.org/refreshed")
    assert kept is not None and kept["title"] == "Refreshed" and kept["cleaned_text"] == "Fresh body."
    assert cache.get_page("https://example.org/still-expired") is None

    # 2. Verify BEGIN IMMEDIATE acquires the write lock before SELECT so concurrent writers wait/serialize
    with db.connect(immediate=True) as conn_a:
        conn_a.execute("SELECT COUNT(*) FROM page_cache").fetchone()
        conn_b = sqlite3.connect(db.db_path, timeout=0.05)
        try:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                conn_b.execute(
                    "UPDATE page_cache SET expires_at = ? WHERE canonical_url = ?",
                    (fresh_iso, key_refreshed),
                )
        finally:
            conn_b.close()


def test_bounded_prune_scan_is_sublinear_across_populated_caches(tmp_path: Path) -> None:
    import sqlite3
    from evidentia.storage.cache import _prune_table_in_conn

    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    created_iso = (t0 - timedelta(hours=1)).isoformat()
    future_outside_window = (t0 + timedelta(hours=24)).isoformat()
    future_inside_window = (t0 + timedelta(hours=1)).isoformat()

    def _measure_vm_steps(
        row_count: int,
        expires_iso: str,
        *,
        use_mid_after_cursor: bool = False,
    ) -> tuple[int, str]:
        suffix = "mid" if use_mid_after_cursor else "start"
        db_path = tmp_path / f"scale_{row_count}_{expires_iso[11:13]}_{suffix}.db"
        db = Database(db_path)
        with db.connect() as conn:
            conn.executemany(
                "INSERT INTO page_cache VALUES (?, 'T', 'example.org', ?, NULL, 'Body.', 1, ?, ?, 0)",
                [
                    (f"{PAGE_CACHE_KEY_VERSION}::https://example.org/{i:06d}", AuthorityTier.GENERAL_WEB.value, created_iso, expires_iso)
                    for i in range(row_count)
                ],
            )
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            if use_mid_after_cursor:
                mid_pk = f"{PAGE_CACHE_KEY_VERSION}::https://example.org/{row_count // 2:06d}"
                start_cursors = (None, (expires_iso, mid_pk))
                plan = conn.execute(
                    "EXPLAIN QUERY PLAN SELECT canonical_url, expires_at FROM page_cache "
                    "WHERE (expires_at, canonical_url) > (?, ?) ORDER BY expires_at ASC, canonical_url ASC LIMIT 10",
                    (expires_iso, mid_pk),
                ).fetchone()[3]
            else:
                start_cursors = (None, None)
                plan = conn.execute(
                    "EXPLAIN QUERY PLAN SELECT canonical_url, expires_at FROM page_cache "
                    "WHERE expires_at <= ? ORDER BY expires_at ASC, canonical_url ASC LIMIT 10",
                    ((t0 + timedelta(hours=15)).isoformat(),),
                ).fetchone()[3]
            steps = 0

            def _count() -> int:
                nonlocal steps
                steps += 1
                return 0

            conn.set_progress_handler(_count, 1)
            deleted, _ = _prune_table_in_conn(
                conn,
                table="page_cache",
                pk_col="canonical_url",
                now=t0,
                max_rows=10,
                max_scan=10,
                start_cursors=start_cursors,
            )
            assert deleted == 0
            return steps, str(plan)
        finally:
            conn.close()

    steps_1k_out, plan_1k = _measure_vm_steps(1000, future_outside_window)
    steps_20k_out, plan_20k = _measure_vm_steps(20000, future_outside_window)
    assert "COVERING INDEX" in plan_1k and "COVERING INDEX" in plan_20k
    assert steps_20k_out <= max(steps_1k_out * 2, 500)

    steps_1k_cont, plan_1k_cont = _measure_vm_steps(1000, future_outside_window, use_mid_after_cursor=True)
    steps_20k_cont, plan_20k_cont = _measure_vm_steps(20000, future_outside_window, use_mid_after_cursor=True)
    assert "COVERING INDEX" in plan_1k_cont and "COVERING INDEX" in plan_20k_cont
    assert steps_20k_cont <= max(steps_1k_cont * 2, 500)

    steps_1k_in, _ = _measure_vm_steps(1000, future_inside_window)
    steps_20k_in, _ = _measure_vm_steps(20000, future_inside_window)
    assert steps_20k_in <= max(steps_1k_in * 2, 500)


def test_mid_range_malformed_timestamp_pruned_by_clear_and_progressive_prune(tmp_path: Path) -> None:
    db = Database(tmp_path / "mid_range_corrupt.db")
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    created_iso = (t0 - timedelta(hours=1)).isoformat()
    valid_future_iso = "2026-06-05T12:00:00+00:00"
    malformed_mid_iso = "2026-99-99-corrupt"
    sample_results = json.dumps([
        SearchResult(title="Hit", url="https://example.org/hit", provider="tavily").model_dump()
    ])

    def _insert_corrupt_pair() -> None:
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO search_cache VALUES (?, 'tavily', 'q_corrupt', ?, ?, ?, 0)",
                ("sk_corrupt_mid", sample_results, created_iso, malformed_mid_iso),
            )
            conn.execute(
                "INSERT INTO page_cache VALUES (?, 'Corrupt', 'example.org', ?, NULL, 'Corrupt body.', 2, ?, ?, 0)",
                (f"{PAGE_CACHE_KEY_VERSION}::https://example.org/corrupt-mid", AuthorityTier.GENERAL_WEB.value, created_iso, malformed_mid_iso),
            )

    with db.connect() as conn:
        for i in range(25):
            conn.execute(
                "INSERT INTO search_cache VALUES (?, 'tavily', ?, ?, ?, ?, 1)",
                (f"sk_valid_{i:03d}", f"q_valid_{i:03d}", sample_results, created_iso, valid_future_iso),
            )
            conn.execute(
                "INSERT INTO page_cache VALUES (?, 'Valid', 'example.org', ?, NULL, 'Valid body.', 2, ?, ?, 1)",
                (f"{PAGE_CACHE_KEY_VERSION}::https://example.org/valid/{i:03d}", AuthorityTier.GENERAL_WEB.value, created_iso, valid_future_iso),
            )
    _insert_corrupt_pair()

    cache = ResearchCache(db, ttl_hours=24, clock=lambda: t0, auto_prune=False)

    # Bounded progressive prune must reach and delete `2026-99-99-corrupt` behind 25 valid future rows.
    r1 = cache.prune_expired(max_rows_per_table=10, max_scan_per_table=10)
    r2 = cache.prune_expired(max_rows_per_table=10, max_scan_per_table=10)
    r3 = cache.prune_expired(max_rows_per_table=10, max_scan_per_table=10)
    assert r1 == {"deleted_search_entries": 0, "deleted_page_entries": 0}
    assert r2 == {"deleted_search_entries": 0, "deleted_page_entries": 0}
    assert r3 == {"deleted_search_entries": 1, "deleted_page_entries": 1}
    assert cache.stats()["search_entries"] == 25
    assert cache.stats()["page_entries"] == 25

    # Explicit clear(expired_only=True) must delete `2026-99-99-corrupt` immediately while preserving valid rows.
    _insert_corrupt_pair()
    assert cache.stats()["search_entries"] == 26
    assert cache.stats()["page_entries"] == 26
    cleared = cache.clear(expired_only=True)
    assert cleared == {"deleted_search_entries": 1, "deleted_page_entries": 1}
    assert cache.stats()["search_entries"] == 25
    assert cache.stats()["page_entries"] == 25
    assert cache.get_page("https://example.org/corrupt-mid") is None
    assert cache.get_page("https://example.org/valid/000") is not None


def test_progressive_cursor_reaches_plus14_expired_row_behind_valid_rows(tmp_path: Path) -> None:
    db = Database(tmp_path / "starvation.db")
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    created_iso = (t0 - timedelta(hours=2)).isoformat()
    valid_1h_iso = (t0 + timedelta(hours=1)).isoformat()  # 2026-06-01T13:00:00+00:00 (valid)
    # 2026-06-02T01:00:00+14:00 == 2026-06-01T11:00:00Z (EXPIRED 1h ago, but sorts AFTER 13:00+00:00!)
    expired_plus14_iso = "2026-06-02T01:00:00+14:00"

    with db.connect() as conn:
        for i in range(25):
            conn.execute(
                "INSERT INTO page_cache VALUES (?, 'Valid', 'example.org', ?, NULL, 'Valid body.', 2, ?, ?, 0)",
                (f"{PAGE_CACHE_KEY_VERSION}::https://example.org/valid/{i:03d}", AuthorityTier.GENERAL_WEB.value, created_iso, valid_1h_iso),
            )
        conn.execute(
            "INSERT INTO page_cache VALUES (?, 'Expired +14', 'example.org', ?, NULL, 'Expired body.', 2, ?, ?, 0)",
            (f"{PAGE_CACHE_KEY_VERSION}::https://example.org/expired-plus14", AuthorityTier.GENERAL_WEB.value, created_iso, expired_plus14_iso),
        )

    cache = ResearchCache(db, ttl_hours=24, clock=lambda: t0, auto_prune=False)

    # Three consecutive bounded passes with max_scan=10 must progress past the 25 valid rows
    # and delete the +14:00 expired row (zero starvation!).
    r1 = cache.prune_expired(max_rows_per_table=10, max_scan_per_table=10)
    r2 = cache.prune_expired(max_rows_per_table=10, max_scan_per_table=10)
    r3 = cache.prune_expired(max_rows_per_table=10, max_scan_per_table=10)

    assert r1["deleted_page_entries"] == 0
    assert r2["deleted_page_entries"] == 0
    assert r3["deleted_page_entries"] == 1
    assert cache.stats()["page_entries"] == 25
    assert cache.get_page("https://example.org/expired-plus14") is None
    assert cache.get_page("https://example.org/valid/000") is not None
