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
