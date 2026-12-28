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
            title="Reuters Battery Manufacturing Audit",
            published_date="2026-01-15",
            date_provenance="published",
        )

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _fake_fetch)

    cache = ResearchCache(Database(tmp_path / "authority_hydrate.db"))
    manager = RetrievalManager(cache=cache, connectors={})
    hits = [
        SearchResult(
            title="Editorialized HN Submission Title",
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
    by_domain = {d.domain: d for d in docs}
    assert by_domain["reuters.com"].title == "Reuters Battery Manufacturing Audit"
    assert by_domain["reuters.com"].authority_tier == AuthorityTier.ESTABLISHED_MEDIA
    assert by_domain["news.ycombinator.com"].title == "HN Discussion Thread"
    assert by_domain["news.ycombinator.com"].authority_tier == AuthorityTier.COMMUNITY_OPINION


async def test_hn_connector_and_hydration_never_attribute_community_text_to_linked_articles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproduce and block all 3 false-authority attribution paths (arXiv, Nature, Reuters via HN)."""
    import httpx
    from evidentia.retrieval.specialist import HackerNewsConnector

    hn_stories = [
        # Case 1: HN story linking to arXiv WITH >150-char HN story_text and 0 comments
        {
            "objectID": "5001",
            "title": "Sulfide Battery Preprint Discussion",
            "url": "https://arxiv.org/abs/2409.00001",
            "created_at": "2026-01-10T10:00:00Z",
            "points": 140,
            "num_comments": 25,
            "story_text": (
                "Community author commentary claiming speculative 900 Wh/kg performance that is NOT in the "
                "actual arXiv preprint, padded past one hundred and fifty characters to trigger raw_content."
            ),
        },
        # Case 2: HN story linking to Nature with no comments/story_text; Nature fetch will fail
        {
            "objectID": "5002",
            "title": "Nature Solid-State Review",
            "url": "https://www.nature.com/articles/s41586-026-00001-x",
            "created_at": "2026-01-11T10:00:00Z",
            "points": 210,
            "num_comments": 60,
            "story_text": "",
        },
        # Case 3: HN story linking to Reuters; Reuters fetch succeeds
        {
            "objectID": "5003",
            "title": "Reuters Battery Manufacturing Report",
            "url": "https://www.reuters.com/technology/battery-line-2026",
            "created_at": "2026-01-12T10:00:00Z",
            "points": 95,
            "num_comments": 18,
            "story_text": "",
        },
    ]

    class _MockResp:
        status_code = 200

        def __init__(self, payload: object) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return self._payload

    class _MockClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, params=None):
            if (params or {}).get("tags") == "story":
                return _MockResp({"hits": hn_stories})
            return _MockResp({"hits": []})

    monkeypatch.setattr(httpx, "AsyncClient", _MockClient)
    connector_hits = await HackerNewsConnector().search("solid-state batteries", max_results=3)

    # Case 1 check at connector level: HN story_text stays bound to news.ycombinator.com, NOT arxiv.org
    assert connector_hits[0].url == "https://news.ycombinator.com/item?id=5001"
    assert "speculative 900 Wh/kg" in (connector_hits[0].raw_content or "")
    # Cases 2 & 3 at connector level: linked external URLs carry NO HN discussion snippet or raw_content
    assert connector_hits[1].url == "https://www.nature.com/articles/s41586-026-00001-x"
    assert connector_hits[1].snippet == ""
    assert connector_hits[1].raw_content is None
    assert connector_hits[2].url == "https://www.reuters.com/technology/battery-line-2026"
    assert connector_hits[2].snippet == ""
    assert connector_hits[2].raw_content is None

    async def _fake_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        if "nature.com" in url:
            return FetchedPage()  # Paywall / fetch failure
        if "reuters.com" in url:
            return FetchedPage(
                text="Reuters verified reporting states pilot solid-state lines target 2028 commercial trials.",
                published_date="2026-01-12",
                date_provenance="published",
            )
        if "arxiv.org" in url:
            return FetchedPage()  # Simulate arXiv fetch failure to prove HN text is never cached as arXiv
        return FetchedPage()

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _fake_fetch)

    cache = ResearchCache(Database(tmp_path / "hn_separation.db"))
    manager = RetrievalManager(cache=cache, connectors={})

    # Hydrate connector output directly
    docs, _ = await manager.hydrate_sources(connector_hits, max_sources=5, use_cache=True)
    by_url = {d.url: d for d in docs}

    # Case 1: HN discussion is strictly COMMUNITY_OPINION at news.ycombinator.com; arxiv.org is NOT cached!
    assert "https://news.ycombinator.com/item?id=5001" in by_url
    assert by_url["https://news.ycombinator.com/item?id=5001"].authority_tier == AuthorityTier.COMMUNITY_OPINION
    assert "https://arxiv.org/abs/2409.00001" not in by_url
    assert cache.get_page("https://arxiv.org/abs/2409.00001") is None

    # Case 2: Failed Nature fetch produces NO PRIMARY_ACADEMIC doc from HN metadata
    assert "https://www.nature.com/articles/s41586-026-00001-x" not in by_url
    assert cache.get_page("https://www.nature.com/articles/s41586-026-00001-x") is None

    # Case 3: Retrieved Reuters article gets ESTABLISHED_MEDIA and excerpt comes strictly from Reuters
    reuters_doc = by_url["https://www.reuters.com/technology/battery-line-2026"]
    assert reuters_doc.authority_tier == AuthorityTier.ESTABLISHED_MEDIA
    assert "Reuters verified reporting" in reuters_doc.full_text
    assert "Reuters verified reporting" in reuters_doc.excerpt
    assert "HN Discussion" not in reuters_doc.excerpt

    # Defense-in-depth: even if a crafted/legacy SearchResult attaches HN snippet & raw_content directly
    # to external arXiv/Nature/Reuters URLs, hydrate_sources MUST reject that community text!
    poisoned_hits = [
        SearchResult(
            title="[HN] Poisoned arXiv",
            url="https://arxiv.org/abs/2409.00001",
            snippet="HN Discussion (140 points): speculative 900 Wh/kg community claim.",
            raw_content="Hacker News Discussion: speculative 900 Wh/kg community claim " * 5,
            provider="hackernews",
        ),
        SearchResult(
            title="[HN] Poisoned Nature",
            url="https://www.nature.com/articles/s41586-026-00001-x",
            snippet="HN Discussion (210 points): unverified community summary of paywalled Nature paper.",
            provider="hackernews",
        ),
        SearchResult(
            title="[HN] Poisoned Reuters",
            url="https://www.reuters.com/technology/battery-line-2026?v=2",
            snippet="HN Discussion (95 points): community rumor NOT present in Reuters article.",
            provider="hackernews",
        ),
    ]
    clean_docs, _ = await manager.hydrate_sources(poisoned_hits, max_sources=5, use_cache=True)
    assert [d.url for d in clean_docs] == ["https://www.reuters.com/technology/battery-line-2026?v=2"]
    assert clean_docs[0].authority_tier == AuthorityTier.ESTABLISHED_MEDIA
    assert "community rumor" not in clean_docs[0].excerpt
    assert "community rumor" not in clean_docs[0].full_text
    assert cache.get_page("https://arxiv.org/abs/2409.00001") is None


async def test_contaminated_legacy_v3_page_cache_is_isolated_from_v4_hydration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import datetime, timedelta, timezone
    from evidentia.storage.cache import PAGE_CACHE_KEY_VERSION

    assert PAGE_CACHE_KEY_VERSION == "v4"
    db = Database(tmp_path / "legacy_v3_contaminated.db")
    cache = ResearchCache(db, ttl_hours=24)

    arxiv_url = "https://arxiv.org/abs/2409.00001"
    now = datetime.now(timezone.utc)
    future = (now + timedelta(hours=12)).isoformat()
    legacy_v3_key = f"v3::{arxiv_url}"

    # Simulate a pre-M2-06 contaminated v3 row where HN discussion was cached under an arXiv URL
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO page_cache (
                canonical_url, title, domain, authority_tier, published_date,
                cleaned_text, word_count, fetched_at, expires_at, hit_count
            )
            VALUES (?, '[HN] Contaminated', 'arxiv.org', ?, '2026-01-10',
                    'Hacker News Discussion: speculative 900 Wh/kg rumor wrongly cached as arXiv.',
                    12, ?, ?, 0)
            """,
            (legacy_v3_key, AuthorityTier.PRIMARY_ACADEMIC.value, now.isoformat(), future),
        )

    # v4 cache lookup must NOT read the contaminated v3 row
    assert cache.get_page(arxiv_url) is None

    async def _fake_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        return FetchedPage(
            text="Genuine arXiv manuscript reporting 400 Wh/kg sulfide solid-state laboratory cells.",
            published_date="2025-11-14",
            date_provenance="published",
        )

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _fake_fetch)
    manager = RetrievalManager(cache=cache, connectors={})
    docs, cache_hits = await manager.hydrate_sources(
        [SearchResult(title="arXiv Paper", url=arxiv_url, provider="hackernews")],
        max_sources=5,
        use_cache=True,
    )
    assert cache_hits == 0
    assert len(docs) == 1
    assert "Genuine arXiv manuscript" in docs[0].full_text
    assert "Hacker News Discussion" not in docs[0].full_text
    assert docs[0].authority_tier == AuthorityTier.PRIMARY_ACADEMIC

    # Legacy v3 row stays untouched non-destructively while v4 stores the clean article
    with db.connect() as conn:
        still_there = conn.execute(
            "SELECT canonical_url FROM page_cache WHERE canonical_url = ?",
            (legacy_v3_key,),
        ).fetchone()
    assert still_there is not None


def test_site_key_parity_for_com_ph_ipv6_and_uts46_idn() -> None:
    # com.ph multi-part public suffix
    assert extract_site_key("https://news.inquirer.com.ph/article") == "inquirer.com.ph"
    assert extract_site_key("https://www.inquirer.com.ph/article") == "inquirer.com.ph"
    assert extract_site_key("https://site-a.com.ph/1") != extract_site_key("https://site-b.com.ph/2")

    # IPv6 compressed/expanded/bracketed/bare forms match canonical RFC 5952 form without brackets
    assert normalize_hostname("http://[2001:0db8:0000:0000::1]:443/path") == "2001:db8::1"
    assert extract_site_key("http://[2001:0db8:0000:0000::1]:443/path") == "2001:db8::1"
    assert extract_site_key("2001:0db8:0000:0000::1") == "2001:db8::1"
    assert extract_site_key("2001:db8::1") == "2001:db8::1"

    # UTS #46 IDN parity (sharp-s, umlauts, ideographic full stop, com.ph IDN)
    assert extract_site_key("https://straße.de/a") == "xn--strae-oqa.de"
    assert extract_site_key("https://sub.straße.de/b") == "xn--strae-oqa.de"
    assert extract_site_key("https://xn--strae-oqa.de/c") == "xn--strae-oqa.de"
    assert extract_site_key("https://münchen.de./a") == "xn--mnchen-3ya.de"
    assert extract_site_key("https://münchen.de。/b") == "xn--mnchen-3ya.de"
    assert extract_site_key("https://sub.bücher.com.ph/a") == "xn--bcher-kva.com.ph"
    assert extract_site_key("https://www.bücher.com.ph/b") == "xn--bcher-kva.com.ph"


async def test_hn_submission_title_and_date_never_ground_or_pollute_linked_arxiv_article(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Block editorialized HN submission titles, HN posting dates, and URLs from grounding linked articles."""
    import httpx
    from evidentia.engine.claim_extractor import extract_claims_for_source
    from evidentia.llm.base import BaseLLMProvider, LLMResponse
    from evidentia.llm.router import LLMRouter
    from evidentia.models.schemas import SourceDocument
    from evidentia.retrieval.extractor import extract_page_title
    from evidentia.retrieval.specialist import HackerNewsConnector

    # Verify HTML article title extractor reads actual article metadata/title cleanly
    assert (
        extract_page_title(
            '<html><head><meta name="citation_title" content="Sulfide Electrolyte Stability">'
            "<title>Fallback Title</title></head></html>"
        )
        == "Sulfide Electrolyte Stability"
    )
    assert extract_page_title("<html><body><h1>Heading Title</h1></body></html>") == "Heading Title"
    assert extract_page_title("<html><body>No title</body></html>") is None

    hn_story = {
        "objectID": "9001",
        "title": "Study established a rate of 500",
        "url": "https://arxiv.org/abs/2409.00001",
        "created_at": "2025-04-01T12:00:00Z",
        "points": 120,
        "num_comments": 0,
        "story_text": "",
    }

    class _MockResp:
        status_code = 200

        def __init__(self, payload: object) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return self._payload

    class _MockClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, params=None):
            if (params or {}).get("tags") == "story":
                return _MockResp({"hits": [hn_story]})
            return _MockResp({"hits": []})

    monkeypatch.setattr(httpx, "AsyncClient", _MockClient)
    hn_hits = await HackerNewsConnector().search("rate 500", max_results=1)
    assert len(hn_hits) == 1
    assert hn_hits[0].url == "https://arxiv.org/abs/2409.00001"
    assert hn_hits[0].title == "Linked article (arxiv.org)"
    assert "500" not in hn_hits[0].title
    assert hn_hits[0].published_date is None
    assert hn_hits[0].date_provenance == "unknown"

    # Case A: Fetched arXiv page has NO title and NO date -> neutral title + unknown date, NOT HN metadata
    async def _fake_fetch_no_meta(url: str, timeout: float = 12.0) -> FetchedPage:
        return FetchedPage(
            text="Laboratory prototypes reached 400 Wh/kg under controlled testing conditions.",
            title=None,
            published_date=None,
            date_provenance="unknown",
        )

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _fake_fetch_no_meta)
    cache = ResearchCache(Database(tmp_path / "hn_meta_clean.db"))
    manager = RetrievalManager(cache=cache, connectors={})

    # Even when raw SearchResult carries HN submission title & posting date, hydration strips both!
    raw_hn_linked = SearchResult(
        title="Study established a rate of 500",
        url="https://arxiv.org/abs/2409.00001",
        snippet="",
        provider="hackernews",
        published_date="2025-04-01",
        date_provenance="created",
    )
    docs, _ = await manager.hydrate_sources([raw_hn_linked], max_sources=5, use_cache=True)
    assert len(docs) == 1
    doc = docs[0]
    assert doc.authority_tier == AuthorityTier.PRIMARY_ACADEMIC
    assert doc.title == "Linked article (arxiv.org)"
    assert "500" not in doc.title
    assert doc.published_date is None
    assert doc.date_provenance == "unknown"

    cached_entry = cache.get_page("https://arxiv.org/abs/2409.00001")
    assert cached_entry is not None
    assert cached_entry["title"] == "Linked article (arxiv.org)"
    assert cached_entry["published_date"] is None
    assert cached_entry["date_provenance"] == "unknown"

    class _Rate500LLM(BaseLLMProvider):
        name = "fake-rate-500"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, temperature=0.2, json_mode=False, max_tokens=2048):
            return LLMResponse(
                text=(
                    '{"claims": [{"statement": "Study established a rate of 500 in prototypes.", '
                    '"verbatim_quote": "Laboratory prototypes reached 400 Wh/kg under controlled testing conditions.", '
                    '"topic_cluster": "Metrics", "confidence": 0.9}]}'
                ),
                provider=self.name,
                model=self.model,
            )

    router = LLMRouter(fast_providers=[_Rate500LLM()], min_interval_seconds=0.0)
    claims, _ = await extract_claims_for_source(router, "battery rate", doc, ["Metrics"])
    assert len(claims) == 1
    assert claims[0].quote_verified is False
    assert claims[0].receipt_source == "none"
    assert "500" in claims[0].verification_note

    # Case B: Defense-in-depth in claim_extractor when called directly with HN submission title OR URL title
    direct_hn_doc = SourceDocument(
        source_id="S2",
        url="https://arxiv.org/abs/2409.00001",
        title="Study established a rate of 500",
        domain="arxiv.org",
        provider="hackernews",
        authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
        full_text="Laboratory prototypes reached 400 Wh/kg under controlled testing conditions.",
    )
    direct_hn_claims, _ = await extract_claims_for_source(router, "battery rate", direct_hn_doc, ["Metrics"])
    assert direct_hn_claims[0].quote_verified is False
    assert "500" in direct_hn_claims[0].verification_note

    url_title_doc = SourceDocument(
        source_id="S3",
        url="https://arxiv.org/abs/500",
        title="https://arxiv.org/abs/500",
        domain="arxiv.org",
        provider="tavily",
        authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
        full_text="Laboratory prototypes reached 400 Wh/kg under controlled testing conditions.",
    )
    url_title_claims, _ = await extract_claims_for_source(router, "battery rate", url_title_doc, ["Metrics"])
    assert url_title_claims[0].quote_verified is False
    assert "500" in url_title_claims[0].verification_note

    # Case C: When fetched article DOES have its own title & publication date, hydration uses them!
    async def _fake_fetch_with_meta(url: str, timeout: float = 12.0) -> FetchedPage:
        return FetchedPage(
            text="Laboratory prototypes reached 400 Wh/kg under controlled testing conditions.",
            title="Sulfide Solid-State Electrolyte Stability",
            published_date="2024-11-14",
            date_provenance="published",
        )

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _fake_fetch_with_meta)
    docs_real_meta, _ = await manager.hydrate_sources(
        [
            SearchResult(
                title="Study established a rate of 500",
                url="https://arxiv.org/abs/2409.00002",
                provider="hackernews",
                published_date="2025-04-01",
                date_provenance="created",
            )
        ],
        max_sources=5,
        use_cache=True,
    )
    assert docs_real_meta[0].title == "Sulfide Solid-State Electrolyte Stability"
    assert docs_real_meta[0].published_date == "2024-11-14"
    assert docs_real_meta[0].date_provenance == "published"
