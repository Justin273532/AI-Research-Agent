"""Offline regression tests for WikipediaConnector MediaWiki TextExtracts contract & provenance."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from evidentia.engine.claim_extractor import extract_claims_for_source
from evidentia.llm.base import BaseLLMProvider, LLMResponse
from evidentia.llm.router import LLMRouter
from evidentia.models.schemas import SearchResult
from evidentia.retrieval.extractor import FetchedPage
from evidentia.retrieval.manager import RetrievalManager
from evidentia.retrieval.specialist import (
    WIKIPEDIA_MAX_EXCHARS,
    WIKIPEDIA_MAX_EXLIMIT,
    WikipediaConnector,
)
from evidentia.storage.cache import ResearchCache
from evidentia.storage.database import Database


async def test_wikipedia_multi_title_respects_textextracts_contract_and_returns_all_hits() -> None:
    recorded_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        recorded_params.append(params)
        if params.get("list") == "search":
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {"pageid": 101, "title": "Solid-state battery", "snippet": "<span class='searchmatch'>Solid-state</span> battery search snippet A."},
                            {"pageid": 102, "title": "EV battery", "snippet": "Electric vehicle <span class='searchmatch'>battery</span> search snippet B."},
                            {"pageid": 103, "title": "Lithium-ion battery", "snippet": "Lithium-ion search snippet C."},
                        ]
                    }
                },
            )
        # Validate official MediaWiki TextExtracts batch contract
        assert params.get("prop") == "extracts|info"
        assert params.get("exintro") == "1"
        assert params.get("explaintext") == "1"
        assert 1 <= int(params["exchars"]) <= WIKIPEDIA_MAX_EXCHARS
        assert 1 <= int(params["exlimit"]) <= WIKIPEDIA_MAX_EXLIMIT
        assert params.get("inprop") == "url"
        assert params.get("redirects") == "1"
        return httpx.Response(
            200,
            json={
                "batchcomplete": "",
                "query": {
                    "redirects": [{"from": "EV battery", "to": "Electric vehicle battery"}],
                    "pages": {
                        "101": {
                            "pageid": 101,
                            "title": "Solid-state battery",
                            "extract": "A solid-state battery uses solid electrodes and a solid electrolyte instead of liquid polymer gels.",
                            "fullurl": "https://en.wikipedia.org/wiki/Solid-state_battery",
                        },
                        "102": {
                            "pageid": 102,
                            "title": "Electric vehicle battery",
                            "extract": "An electric vehicle battery powers electric motors in battery electric vehicles and plug-in hybrids.",
                            "fullurl": "https://en.wikipedia.org/wiki/Electric_vehicle_battery",
                        },
                        "103": {
                            "pageid": 103,
                            "title": "Lithium-ion battery",
                            "extract": "A lithium-ion battery is a rechargeable battery that uses reversible intercalation of Li+ ions.",
                            "fullurl": "javascript:alert(1)",  # Unsafe URL must be rejected
                        },
                    },
                },
            },
        )

    connector = WikipediaConnector(transport=httpx.MockTransport(handler))
    results = await connector.search("solid-state EV battery", max_results=3)

    assert len(recorded_params) == 2  # 1 search + 1 batch intro extract (zero fallback calls)
    assert len(results) == 3

    # All 3 hits receive intro extracts (including redirected EV battery), labeled as intro_extract
    assert results[0].title == "Solid-state battery — Wikipedia"
    assert results[0].url == "https://en.wikipedia.org/wiki/Solid-state_battery"
    assert "solid electrolyte" in results[0].snippet
    assert results[0].raw_content is None
    assert results[0].content_kind == "intro_extract"

    assert results[1].title == "EV battery — Wikipedia"
    assert results[1].url == "https://en.wikipedia.org/wiki/Electric_vehicle_battery"
    assert "powers electric motors" in results[1].snippet
    assert results[1].raw_content is None
    assert results[1].content_kind == "intro_extract"

    # Unsafe fullurl falls back to canonical Wikipedia URL
    assert results[2].url == "https://en.wikipedia.org/wiki/Lithium-ion_battery"
    assert "intercalation of Li+ ions" in results[2].snippet
    assert results[2].raw_content is None
    assert results[2].content_kind == "intro_extract"


async def test_wikipedia_partial_batch_uses_bounded_concurrency_and_preserves_sanitized_snippets() -> None:
    in_flight = 0
    peak_in_flight = 0
    fallback_titles: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak_in_flight
        params = dict(request.url.params)
        if params.get("list") == "search":
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {"pageid": 1, "title": "Topic A", "snippet": "Search snippet A"},
                            {"pageid": 2, "title": "Topic B", "snippet": "<span class='searchmatch'>Topic B</span> snippet &amp; notes"},
                            {"pageid": 3, "title": "Topic C", "snippet": "<script>evil()</script>Topic C <b>snippet</b>"},
                            {"pageid": 4, "title": "Topic D", "snippet": "Topic D <span class='searchmatch'>fallback</span>"},
                            {"pageid": 5, "title": "Topic E", "snippet": "Topic E snippet"},
                            {"pageid": 6, "title": "Topic F", "snippet": "Topic F snippet"},
                        ]
                    }
                },
            )

        titles = params.get("titles", "").split("|")
        assert params.get("exintro") == "1"
        assert int(params["exchars"]) <= WIKIPEDIA_MAX_EXCHARS
        assert int(params["exlimit"]) <= WIKIPEDIA_MAX_EXLIMIT

        if len(titles) > 1:
            # Simulate MediaWiki returning only Topic A in the batch and omitting B..F
            return httpx.Response(
                200,
                json={
                    "continue": {"excontinue": 1},
                    "query": {
                        "pages": {
                            "1": {
                                "pageid": 1,
                                "title": "Topic A",
                                "extract": "Intro extract for Topic A.",
                                "fullurl": "https://en.wikipedia.org/wiki/Topic_A",
                            },
                            "2": {"pageid": 2, "title": "Topic B", "fullurl": "https://en.wikipedia.org/wiki/Topic_B"},
                            "3": {"pageid": 3, "title": "Topic C", "fullurl": "https://en.wikipedia.org/wiki/Topic_C"},
                            "4": {"pageid": 4, "title": "Topic D", "fullurl": "https://en.wikipedia.org/wiki/Topic_D"},
                            "5": {"pageid": 5, "title": "Topic E", "fullurl": "https://en.wikipedia.org/wiki/Topic_E"},
                            "6": {"pageid": 6, "title": "Topic F", "missing": ""},
                        }
                    },
                },
            )

        # Single-title fallback call: measure peak concurrency
        title = titles[0]
        fallback_titles.append(title)
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        try:
            await asyncio.sleep(0.02)
            if title == "Topic B":
                return httpx.Response(
                    200,
                    json={
                        "query": {
                            "pages": {
                                "2": {
                                    "pageid": 2,
                                    "title": "Topic B",
                                    "extract": "Recovered intro extract for Topic B.",
                                    "fullurl": "https://en.wikipedia.org/wiki/Topic_B",
                                }
                            }
                        }
                    },
                )
            if title == "Topic C":
                return httpx.Response(500, text="Temporary MediaWiki error")
            return httpx.Response(200, json={"query": {"pages": {"0": {"title": title, "missing": True}}}})
        finally:
            in_flight -= 1

    connector = WikipediaConnector(
        transport=httpx.MockTransport(handler),
        fallback_concurrency=2,
        max_fallback_requests=3,
    )
    results = await connector.search("multi topic", max_results=6)

    assert len(results) == 6
    assert peak_in_flight <= 2
    assert len(fallback_titles) == 3  # Bounded by max_fallback_requests=3 (B, C, D)

    # A: batch intro, B: recovered intro, C..F: sanitized search snippets (never blank!)
    assert results[0].snippet == "Intro extract for Topic A."
    assert results[0].content_kind == "intro_extract"

    assert results[1].snippet == "Recovered intro extract for Topic B."
    assert results[1].content_kind == "intro_extract"

    assert results[2].snippet == "Topic C snippet"
    assert "<script>" not in results[2].snippet and "evil" not in results[2].snippet
    assert results[2].content_kind == "search_snippet"
    assert results[2].url == "https://en.wikipedia.org/wiki/Topic_C"

    assert results[3].snippet == "Topic D fallback"
    assert results[3].content_kind == "search_snippet"
    assert results[4].snippet == "Topic E snippet"
    assert results[4].content_kind == "search_snippet"
    assert results[5].snippet == "Topic F snippet"
    assert results[5].content_kind == "search_snippet"
    assert all(r.raw_content is None for r in results)


async def test_wikipedia_batch_failure_preserves_sanitized_snippets_without_amplifying_requests() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        params = dict(request.url.params)
        if params.get("list") == "search":
            assert int(params["srlimit"]) <= WIKIPEDIA_MAX_EXLIMIT
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {"pageid": 11, "title": "CAP theorem", "snippet": "The <span class='searchmatch'>CAP</span> theorem states consistency &amp; availability trade-offs."},
                            {"pageid": 12, "title": "PACELC theorem", "snippet": "PACELC extends <span class='searchmatch'>CAP</span> with latency."},
                            {"pageid": 13, "title": "Eventual consistency", "snippet": "Eventual consistency guarantees convergence."},
                        ]
                    }
                },
            )
        return httpx.Response(503, text="Service Unavailable")

    connector = WikipediaConnector(transport=httpx.MockTransport(handler))
    results = await connector.search("CAP theorem", max_results=50)

    assert call_count == 2  # 1 search + 1 failed batch; zero fallback storm on outage
    assert len(results) == 3
    assert results[0].snippet == "The CAP theorem states consistency & availability trade-offs."
    assert results[1].snippet == "PACELC extends CAP with latency."
    assert results[2].snippet == "Eventual consistency guarantees convergence."
    assert all(r.content_kind == "search_snippet" and r.raw_content is None for r in results)


async def test_wikipedia_intro_extract_stays_excerpt_only_when_full_page_fetch_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    intro_text = (
        "A solid-state battery uses solid electrodes and a solid electrolyte, instead of liquid or polymer gel "
        "electrolytes found in lithium-ion batteries. Prototype cells have demonstrated 400 Wh/kg in laboratory tests."
    )

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        if params.get("list") == "search":
            return httpx.Response(
                200,
                json={"query": {"search": [{"pageid": 1, "title": "Solid-state battery", "snippet": "Short search hit."}]}},
            )
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": {
                        "1": {
                            "pageid": 1,
                            "title": "Solid-state battery",
                            "extract": intro_text,
                            "fullurl": "https://en.wikipedia.org/wiki/Solid-state_battery",
                        }
                    }
                }
            },
        )

    connector = WikipediaConnector(transport=httpx.MockTransport(handler))
    hits = await connector.search("solid-state battery", max_results=1)
    assert len(hits) == 1 and hits[0].content_kind == "intro_extract"

    # Simulate failed full-page HTML fetch during hydration
    async def _failed_fetch(_url: str, timeout: float = 12.0) -> FetchedPage:
        return FetchedPage(text="", published_date=None)

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _failed_fetch)

    cache = ResearchCache(Database(tmp_path / "wiki_prov.db"))
    manager = RetrievalManager(cache=cache, connectors={"wikipedia": connector})
    docs, _ = await manager.hydrate_sources(hits, max_sources=2, use_cache=True)

    assert len(docs) == 1
    doc = docs[0]
    assert doc.full_text == ""
    assert "400 Wh/kg in laboratory tests" in doc.excerpt
    assert cache.get_page(doc.url) is None

    # Even if raw_content were populated on an intro_extract, hydrate_sources must not treat it as full_text
    forced_intro_hit = SearchResult(
        title="Forced Intro",
        url="https://en.wikipedia.org/wiki/Forced_intro",
        snippet=intro_text,
        raw_content=intro_text * 2,
        provider="wikipedia",
        content_kind="intro_extract",
    )
    forced_docs, _ = await manager.hydrate_sources([forced_intro_hit], max_sources=2, use_cache=True)
    assert forced_docs[0].full_text == ""
    assert "400 Wh/kg" in forced_docs[0].excerpt

    # Claim verified against the intro excerpt must record receipt_source="excerpt" (never "full_text")
    class _SingleClaimLLM(BaseLLMProvider):
        name = "mock-fast"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2):
            return LLMResponse(
                text=json.dumps({
                    "claims": [{
                        "statement": "Prototype solid-state cells demonstrated 400 Wh/kg in lab tests.",
                        "verbatim_quote": "Prototype cells have demonstrated 400 Wh/kg in laboratory tests.",
                        "topic_cluster": "Performance",
                        "confidence": 0.85,
                    }]
                }),
                provider=self.name,
                model=self.model,
            )

    router = LLMRouter(fast_providers=[_SingleClaimLLM()], min_interval_seconds=0.0, retry_base_delay=0.0)
    claims, _ = await extract_claims_for_source(router, "solid-state battery", doc, ["Performance"])
    assert len(claims) == 1
    assert claims[0].quote_verified is True
    assert claims[0].receipt_source == "excerpt"
    assert doc.content_kind == "intro_extract"


async def test_wikipedia_http_200_maxlag_error_does_not_trigger_fallback_requests() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        params = dict(request.url.params)
        if params.get("list") == "search":
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {"pageid": 1, "title": "Topic A", "snippet": "Snippet A <span class='searchmatch'>hit</span>."},
                            {"pageid": 2, "title": "Topic B", "snippet": "Snippet B hit."},
                            {"pageid": 3, "title": "Topic C", "snippet": "Snippet C hit."},
                        ]
                    }
                },
            )
        # MediaWiki frequently returns HTTP 200 with an API-level maxlag error body
        return httpx.Response(
            200,
            json={"error": {"code": "maxlag", "info": "Waiting for db: 5 seconds lagged."}},
        )

    connector = WikipediaConnector(transport=httpx.MockTransport(handler))
    results = await connector.search("lagged query", max_results=3)

    assert call_count == 2  # 1 search + 1 maxlag batch error; ZERO fallback amplification
    assert len(results) == 3
    assert [r.snippet for r in results] == ["Snippet A hit.", "Snippet B hit.", "Snippet C hit."]
    assert all(r.content_kind == "search_snippet" and r.raw_content is None for r in results)

    # list=search HTTP 200 API error raises explicitly rather than returning silent empty success
    def search_error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": {"code": "maxlag", "info": "Waiting for lag"}})

    err_connector = WikipediaConnector(transport=httpx.MockTransport(search_error_handler))
    with pytest.raises(RuntimeError, match="maxlag"):
        await err_connector.search("lagged query", max_results=3)


async def test_legacy_v2_search_and_page_caches_cannot_fabricate_wikipedia_full_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from datetime import datetime, timedelta, timezone
    from evidentia.api.demo_data import build_demo_report
    from evidentia.engine.synthesizer import render_report_markdown
    from evidentia.models.schemas import AuthorityTier

    db = Database(tmp_path / "legacy_wiki_cache.db")
    cache = ResearchCache(db, ttl_hours=24)
    url = "https://en.wikipedia.org/wiki/Solid-state_battery"
    intro_text = (
        "A solid-state battery uses solid electrodes and a solid electrolyte, instead of liquid or polymer gel "
        "electrolytes found in lithium-ion batteries. Prototype cells have demonstrated 400 Wh/kg in laboratory tests."
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    future_iso = (datetime.now(timezone.utc) + timedelta(hours=12)).isoformat()

    # Seed BOTH legacy v2 search_cache (pre-M2-02 Wikipedia hit with raw_content and content_kind=None)
    # and legacy v2:: page_cache (pre-M2-02 Wikipedia intro cached as full_text)
    legacy_search_key = hashlib.sha256(b"v2::wikipedia::solid-state battery::3").hexdigest()
    legacy_search_payload = json.dumps([
        {
            "title": "Solid-state battery — Wikipedia",
            "url": url,
            "snippet": intro_text[:120],
            "provider": "wikipedia",
            "raw_content": intro_text,
            "score": 0.75,
        }
    ])
    legacy_page_key = f"v2::{url}"
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO search_cache (cache_key, provider, normalized_query, results_json, created_at, expires_at, hit_count)
            VALUES (?, 'wikipedia', 'solid-state battery', ?, ?, ?, 0)
            """,
            (legacy_search_key, legacy_search_payload, now_iso, future_iso),
        )
        conn.execute(
            """
            INSERT INTO page_cache (
                canonical_url, title, domain, authority_tier, published_date,
                cleaned_text, word_count, fetched_at, expires_at, hit_count
            )
            VALUES (?, 'Solid-state battery — Wikipedia', 'en.wikipedia.org', ?, NULL, ?, ?, ?, ?, 0)
            """,
            (legacy_page_key, AuthorityTier.ESTABLISHED_MEDIA.value, intro_text, len(intro_text.split()), now_iso, future_iso),
        )

    # 1. v3 cache lookups must ignore both legacy v2 rows WITHOUT deleting them
    assert cache.get_search("wikipedia", "solid-state battery", 3) is None
    assert cache.get_page(url) is None
    with db.connect() as conn:
        assert conn.execute("SELECT 1 FROM search_cache WHERE cache_key = ?", (legacy_search_key,)).fetchone() is not None
        assert conn.execute("SELECT 1 FROM page_cache WHERE canonical_url = ?", (legacy_page_key,)).fetchone() is not None

    # 2. End-to-end search_one -> hydrate_sources -> claim extraction must miss both legacy v2 caches,
    #    fetch fresh v3 intro_extract results, never fabricate full_text, and preserve legacy rows.
    async def _failed_fetch(_url: str, timeout: float = 12.0) -> FetchedPage:
        return FetchedPage(text="", published_date=None)

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _failed_fetch)

    def wiki_handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        if params.get("list") == "search":
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {"pageid": 1, "title": "Solid-state battery", "snippet": "Solid-state snippet."},
                            {"pageid": 2, "title": "Lithium-ion battery", "snippet": "Lithium-ion battery search snippet fallback describing rechargeable cell chemistry."},
                        ]
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": {
                        "1": {
                            "pageid": 1,
                            "title": "Solid-state battery",
                            "extract": intro_text,
                            "fullurl": url,
                        },
                        "2": {"pageid": 2, "title": "Lithium-ion battery", "missing": ""},
                    }
                }
            },
        )

    connector = WikipediaConnector(transport=httpx.MockTransport(wiki_handler), max_fallback_requests=0)
    manager = RetrievalManager(cache=cache, connectors={"wikipedia": connector})

    # First search_one misses legacy v2 search_cache and populates v3 search_cache
    s_exec1 = await manager.search_one("wikipedia", "solid-state battery", max_results=3, use_cache=True)
    assert s_exec1.cache_hit is False
    assert [r.content_kind for r in s_exec1.results] == ["intro_extract", "search_snippet"]

    # Second search_one hits the fresh v3 search_cache while preserving intro_extract provenance
    s_exec2 = await manager.search_one("wikipedia", "solid-state battery", max_results=3, use_cache=True)
    assert s_exec2.cache_hit is True
    assert [r.content_kind for r in s_exec2.results] == ["intro_extract", "search_snippet"]

    # Hydrating the v3-cached Wikipedia hits misses legacy v2:: page_cache and keeps excerpt-only provenance
    docs, page_hits = await manager.hydrate_sources(s_exec2.results, max_sources=5, use_cache=True)
    assert page_hits == 0
    assert len(docs) == 2
    assert docs[0].full_text == "" and docs[0].content_kind == "intro_extract"
    assert docs[1].full_text == "" and docs[1].content_kind == "search_snippet"

    class _VerifyQuoteLLM(BaseLLMProvider):
        name = "mock-fast"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2):
            return LLMResponse(
                text=json.dumps({
                    "claims": [{
                        "statement": "Prototype cells demonstrated 400 Wh/kg in laboratory tests.",
                        "verbatim_quote": "Prototype cells have demonstrated 400 Wh/kg in laboratory tests.",
                        "topic_cluster": "Performance",
                        "confidence": 0.9,
                    }]
                }),
                provider=self.name,
                model=self.model,
            )

    router = LLMRouter(fast_providers=[_VerifyQuoteLLM()], min_interval_seconds=0.0, retry_base_delay=0.0)
    claims, _ = await extract_claims_for_source(router, "solid-state battery", docs[0], ["Performance"])
    assert len(claims) == 1
    assert claims[0].quote_verified is True
    assert claims[0].receipt_source == "excerpt"

    # Markdown report export distinguishes intro extract from search snippet
    report = build_demo_report()
    report.sources = docs
    report.sections[0].source_ids = ["S1", "S2"]
    md = render_report_markdown(report)
    assert "· intro extract" in md
    assert "· search snippet" in md


async def test_mixed_source_preserves_intro_excerpt_kind_when_full_page_fetch_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    intro_109 = (
        "Intro summary notes pilot sulfide cells reached 400 Wh/kg in 2025 lab prototypes before scale-up challenges."
    )
    full_page_655 = (
        "Full article body covers commercial manufacturing timelines, supply-chain bottlenecks, and electrolyte "
        "interface stability across automotive pilot lines. Independent industry audits found pilot pack costs "
        "dropped below $75/kWh in controlled trials during 2026 while cycle life exceeded 1,200 full charge cycles "
        "under standard thermal conditions. Manufacturers reported that dry-room humidity controls and sulfide "
        "separator yield remain key engineering constraints before mass-market deployment in high-volume vehicles, "
        "even as automotive joint ventures expand pilot capacity across Japan, South Korea, and Europe."
    )
    assert len(intro_109) == 108 or 100 <= len(intro_109) <= 120
    assert len(full_page_655) >= 600

    async def _full_fetch(_url: str, timeout: float = 12.0) -> FetchedPage:
        return FetchedPage(text=full_page_655, published_date="2026-02-01")

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _full_fetch)

    cache = ResearchCache(Database(tmp_path / "mixed_intro.db"))
    manager = RetrievalManager(cache=cache, connectors={})
    hit = SearchResult(
        title="Solid-state battery — Wikipedia",
        url="https://en.wikipedia.org/wiki/Solid-state_battery",
        snippet=intro_109,
        raw_content=None,
        provider="wikipedia",
        content_kind="intro_extract",
    )

    docs, _ = await manager.hydrate_sources([hit], max_sources=2, use_cache=True)
    assert len(docs) == 1
    doc = docs[0]
    assert doc.full_text == full_page_655
    assert doc.excerpt == intro_109
    assert doc.content_kind == "full_page"
    assert doc.excerpt_kind == "intro_extract"

    class _MixedClaimsLLM(BaseLLMProvider):
        name = "mock-fast"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2):
            return LLMResponse(
                text=json.dumps({
                    "claims": [
                        {
                            "statement": "Pilot pack costs dropped below $75/kWh in controlled trials.",
                            "verbatim_quote": "pilot pack costs dropped below $75/kWh in controlled trials during 2026",
                            "topic_cluster": "Cost",
                            "confidence": 0.9,
                        },
                        {
                            "statement": "Pilot sulfide cells reached 400 Wh/kg in 2025 lab prototypes.",
                            "verbatim_quote": "pilot sulfide cells reached 400 Wh/kg in 2025 lab prototypes",
                            "topic_cluster": "Performance",
                            "confidence": 0.85,
                        },
                    ]
                }),
                provider=self.name,
                model=self.model,
            )

    router = LLMRouter(fast_providers=[_MixedClaimsLLM()], min_interval_seconds=0.0, retry_base_delay=0.0)
    claims, _ = await extract_claims_for_source(router, "solid-state battery", doc, ["Cost", "Performance"])
    assert len(claims) == 2
    assert claims[0].quote_verified is True and claims[0].receipt_source == "full_text"
    assert claims[1].quote_verified is True and claims[1].receipt_source == "excerpt"
    # Even though full_text succeeded, excerpt provenance remains explicitly intro_extract
    assert doc.excerpt_kind == "intro_extract"
