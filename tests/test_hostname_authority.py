"""Offline regression tests for normalized hostname authority classification & independence accounting (M2-06)."""

from __future__ import annotations

from pathlib import Path
import pytest

from evidentia.models.schemas import AuthorityTier, SearchResult
from evidentia.retrieval.base import (
    classify_authority_tier,
    extract_domain,
    extract_site_key,
    normalize_hostname,
)
from evidentia.retrieval.extractor import FetchedPage
from evidentia.retrieval.manager import RetrievalManager, rank_search_hits
from evidentia.storage.cache import ResearchCache, canonicalize_url, make_page_cache_key
from evidentia.storage.database import Database


@pytest.mark.parametrize(
    ("url", "provider", "expected_tier"),
    [
        # Established media discovered through community connector (Hacker News) retain ESTABLISHED_MEDIA
        ("https://www.reuters.com/technology/solid-state-batteries-2026", "hackernews", AuthorityTier.ESTABLISHED_MEDIA),
        ("https://WWW.REUTERS.COM:443/technology/solid-state-batteries-2026", "hackernews", AuthorityTier.ESTABLISHED_MEDIA),
        ("https://www.bbc.co.uk/news/science-environment-12345", "hackernews", AuthorityTier.ESTABLISHED_MEDIA),
        ("https://en.wikipedia.org/wiki/CAP_theorem", "hackernews", AuthorityTier.ESTABLISHED_MEDIA),
        ("https://arstechnica.com/science/2026/05/battery-study/", "hackernews", AuthorityTier.ESTABLISHED_MEDIA),
        ("https://spectrum.ieee.org/solid-state-battery", "hackernews", AuthorityTier.ESTABLISHED_MEDIA),
        # Academic sources discovered through community or web connectors retain PRIMARY_ACADEMIC
        ("https://www.nature.com/articles/s41586-024-00001-x", "hackernews", AuthorityTier.PRIMARY_ACADEMIC),
        ("https://ARXIV.ORG:443/abs/2409.00001", "hackernews", AuthorityTier.PRIMARY_ACADEMIC),
        ("https://ieeexplore.ieee.org/document/9999999", "hackernews", AuthorityTier.PRIMARY_ACADEMIC),
        ("https://pubmed.ncbi.nlm.nih.gov/12345678/", "duckduckgo", AuthorityTier.PRIMARY_ACADEMIC),
        # Official primary sources with uppercase, default/explicit ports, and trailing FQDN dots
        ("https://docs.python.org/3/whatsnew/3.13.html", "tavily", AuthorityTier.OFFICIAL_PRIMARY),
        ("https://DOCS.PYTHON.ORG:443/3/whatsnew/3.13.html", "tavily", AuthorityTier.OFFICIAL_PRIMARY),
        ("http://docs.python.org:80/3/whatsnew/3.13.html", "hackernews", AuthorityTier.OFFICIAL_PRIMARY),
        ("https://docs.python.org.:443/3/whatsnew/3.13.html", "duckduckgo", AuthorityTier.OFFICIAL_PRIMARY),
        ("https://docs.python.org:8443/3/whatsnew/3.13.html", "tavily", AuthorityTier.OFFICIAL_PRIMARY),
        ("https://DOCS.GITHUB.COM:443/en/actions", "hackernews", AuthorityTier.OFFICIAL_PRIMARY),
        ("https://mit.edu:443/research", "hackernews", AuthorityTier.OFFICIAL_PRIMARY),
        ("https://www.nih.gov./news-events", "tavily", AuthorityTier.OFFICIAL_PRIMARY),
        # Community sources remain COMMUNITY_OPINION regardless of connector or port/case
        ("https://news.ycombinator.com/item?id=12345", "hackernews", AuthorityTier.COMMUNITY_OPINION),
        ("https://NEWS.YCOMBINATOR.COM:443/item?id=12345", "tavily", AuthorityTier.COMMUNITY_OPINION),
        ("https://github.com/randomuser/randomrepo", "tavily", AuthorityTier.COMMUNITY_OPINION),
        ("https://github.com/randomuser/randomrepo", "hackernews", AuthorityTier.COMMUNITY_OPINION),
        ("https://gist.github.com/randomuser/12345", "duckduckgo", AuthorityTier.COMMUNITY_OPINION),
        ("https://www.reddit.com/r/MachineLearning/comments/abc/", "hackernews", AuthorityTier.COMMUNITY_OPINION),
        ("https://author.substack.com/p/benchmark-notes", "hackernews", AuthorityTier.COMMUNITY_OPINION),
        ("https://medium.com/@author/post", "tavily", AuthorityTier.COMMUNITY_OPINION),
        # Arbitrary prefixes, lookalikes, spoofed connector pairings, and unclassified blogs stay GENERAL_WEB
        ("https://docs.example.com/guide", "tavily", AuthorityTier.GENERAL_WEB),
        ("https://developer.example.com/guide", "duckduckgo", AuthorityTier.GENERAL_WEB),
        ("https://documentation.example.com/guide", "duckduckgo", AuthorityTier.GENERAL_WEB),
        ("https://spec.example.com/v1", "duckduckgo", AuthorityTier.GENERAL_WEB),
        ("https://standards.example.com/v1", "duckduckgo", AuthorityTier.GENERAL_WEB),
        ("https://reuters.com.evil.example/article", "hackernews", AuthorityTier.GENERAL_WEB),
        ("https://arxiv.org.evil.example/abs/1", "arxiv", AuthorityTier.GENERAL_WEB),
        ("https://wikipedia.org.evil.example/wiki/CAP", "wikipedia", AuthorityTier.GENERAL_WEB),
        ("https://mit.edu.evil.example/paper", "tavily", AuthorityTier.GENERAL_WEB),
        ("https://notreuters.com/world", "tavily", AuthorityTier.GENERAL_WEB),
        ("https://reuters.com@evil.example/article", "hackernews", AuthorityTier.GENERAL_WEB),
        ("https://random-blog.example/post", "hackernews", AuthorityTier.GENERAL_WEB),
        # Malformed ports and non-HTTP schemes fail closed to GENERAL_WEB
        ("https://docs.python.org:99999/3/", "tavily", AuthorityTier.GENERAL_WEB),
        ("https://docs.python.org:0/3/", "tavily", AuthorityTier.GENERAL_WEB),
        ("https://docs.python.org:abc/3/", "tavily", AuthorityTier.GENERAL_WEB),
        ("ftp://reuters.com/archive.txt", "tavily", AuthorityTier.GENERAL_WEB),
        ("javascript:alert(1)", "tavily", AuthorityTier.GENERAL_WEB),
    ],
)
def test_classify_authority_tier_uses_normalized_hostname_and_linked_source(
    url: str, provider: str, expected_tier: AuthorityTier
) -> None:
    assert classify_authority_tier(url, provider) == expected_tier


def test_hostname_normalization_and_site_key_preserve_resource_identity_contract() -> None:
    # Case, default port, and trailing dot normalize consistently for display/authority/site grouping
    variants = [
        "https://docs.python.org/3/library/asyncio.html",
        "https://DOCS.PYTHON.ORG/3/library/asyncio.html",
        "https://docs.python.org:443/3/library/asyncio.html",
        "https://docs.python.org.:443/3/library/asyncio.html",
        "http://docs.python.org:80/3/library/asyncio.html",
    ]
    for url in variants:
        assert normalize_hostname(url) == "docs.python.org"
        assert extract_domain(url) == "docs.python.org"
        assert extract_site_key(url) == "python.org"

    # Degenerate www.<tld> does not lose its TLD
    assert extract_domain("https://www.gov/page") == "www.gov"
    assert extract_domain("https://www.nih.gov/page") == "nih.gov"

    # Subdomains group under one registrable site; multi-part public suffixes keep distinct orgs separate
    assert extract_site_key("https://blog.example.com/a") == "example.com"
    assert extract_site_key("https://docs.example.com/b") == "example.com"
    assert extract_site_key("https://WWW.EXAMPLE.COM:443/c") == "example.com"
    assert extract_site_key("https://en.wikipedia.org/wiki/A") == "wikipedia.org"
    assert extract_site_key("https://fr.wikipedia.org/wiki/A") == "wikipedia.org"
    assert extract_site_key("https://news.bbc.co.uk/a") == "bbc.co.uk"
    assert extract_site_key("https://www.bbc.co.uk/b") == "bbc.co.uk"
    assert extract_site_key("https://oxford.ac.uk/a") == "oxford.ac.uk"
    assert extract_site_key("https://cambridge.ac.uk/b") == "cambridge.ac.uk"
    assert extract_site_key("https://oxford.ac.uk/a") != extract_site_key("https://cambridge.ac.uk/b")

    # Resource identity in cache (`canonicalize_url` / `make_page_cache_key`) MUST remain distinct!
    assert canonicalize_url("http://reuters.com/a") != canonicalize_url("https://reuters.com/a")
    assert canonicalize_url("https://www.reuters.com/a") != canonicalize_url("https://reuters.com/a")
    assert make_page_cache_key("https://docs.python.org:8443/3/") != make_page_cache_key("https://docs.python.org/3/")


def test_rank_search_hits_caps_distinct_subdomains_and_ports_of_same_site() -> None:
    group = [
        SearchResult(title="Blog", url="https://blog.example.com/1", provider="duckduckgo"),
        SearchResult(title="Docs", url="https://docs.example.com/2", provider="duckduckgo"),
        SearchResult(title="Port", url="https://EXAMPLE.COM:443/3", provider="duckduckgo"),
        SearchResult(title="News", url="https://news.example.com/4", provider="duckduckgo"),
        SearchResult(title="Independent", url="https://independent.org/article", provider="duckduckgo"),
    ]
    ranked = rank_search_hits([group], max_per_domain=2)
    # Only the first 2 hits from `example.com` stay in primary; `independent.org` takes slot 3
    assert [h.title for h in ranked[:3]] == ["Blog", "Docs", "Independent"]
    assert [h.title for h in ranked[3:]] == ["Port", "News"]


async def test_hydration_classifies_linked_source_not_community_discovery_channel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _fake_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        return FetchedPage(
            text=f"Complete technical report content retrieved from {url} with detailed evidence and benchmarks.",
            published_date="2026-01-15",
            date_provenance="published",
        )

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _fake_fetch)

    cache = ResearchCache(Database(tmp_path / "authority_hydrate.db"))
    manager = RetrievalManager(cache=cache, connectors={})
    hits = [
        SearchResult(
            title="Reuters Linked via HN",
            url="https://WWW.REUTERS.COM:443/technology/battery-audit",
            snippet="short",
            provider="hackernews",
        ),
        SearchResult(
            title="HN Discussion Thread",
            url="https://news.ycombinator.com/item?id=44102938",
            snippet="short",
            provider="hackernews",
            raw_content="Practitioner thread on battery manufacturing costs with detailed field feedback and analysis." * 3,
        ),
    ]

    docs, _ = await manager.hydrate_sources(hits, max_sources=5, use_cache=True)
    by_title = {d.title: d for d in docs}
    assert by_title["Reuters Linked via HN"].domain == "reuters.com"
    assert by_title["Reuters Linked via HN"].authority_tier == AuthorityTier.ESTABLISHED_MEDIA
    assert by_title["HN Discussion Thread"].domain == "news.ycombinator.com"
    assert by_title["HN Discussion Thread"].authority_tier == AuthorityTier.COMMUNITY_OPINION
