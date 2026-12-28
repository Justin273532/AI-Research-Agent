"""Offline regression tests for bounded retrieval backfill, concurrency caps, and pipeline guards."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from evidentia.config import Settings
from evidentia.engine.pipeline import ResearchPipeline
from evidentia.llm.base import BaseLLMProvider, LLMResponse
from evidentia.llm.router import LLMRouter
from evidentia.models.schemas import SearchResult
from evidentia.retrieval.base import BaseSearchConnector
from evidentia.retrieval.extractor import FetchedPage
from evidentia.retrieval.manager import (
    HYDRATION_MAX_CONCURRENCY,
    RetrievalManager,
)
from evidentia.storage.cache import ResearchCache
from evidentia.storage.database import Database
from evidentia.storage.trace_store import TraceStore


def _make_hit(idx: int, *, snippet: str = "", content_kind=None, provider: str = "duckduckgo") -> SearchResult:
    return SearchResult(
        title=f"Candidate {idx}",
        url=f"https://domain-{idx}.example.org/article-{idx}",
        snippet=snippet,
        provider=provider,
        content_kind=content_kind,
    )


async def test_hydrate_backfills_failed_empty_and_thin_candidates_without_caching_stubs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempted: list[str] = []

    async def _fake_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        attempted.append(url)
        if "article-0" in url:
            raise TimeoutError("Simulated fetch timeout")
        if "article-1" in url:
            return FetchedPage(text="Access denied")  # 13-char unusable stub
        if "article-2" in url:
            return FetchedPage(text="")  # empty page + thin 20-char snippet
        return FetchedPage(
            text=f"Full retrieved article body for {url} with detailed verified benchmark numbers and analysis.",
            published_date="2026-01-15",
        )

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _fake_fetch)

    cache = ResearchCache(Database(tmp_path / "backfill.db"))
    manager = RetrievalManager(cache=cache, connectors={})
    hits = [
        _make_hit(0, snippet=""),
        _make_hit(1, snippet=""),
        _make_hit(2, snippet="Too short snippet."),  # < 40 chars
        _make_hit(3, snippet="Good candidate 3"),
        _make_hit(4, snippet="Good candidate 4"),
        _make_hit(5, snippet="Good candidate 5"),
        _make_hit(6, snippet="Unused candidate 6"),
    ]

    docs, cache_hits = await manager.hydrate_sources(hits, max_sources=3, use_cache=True, start_index=4)
    assert cache_hits == 0
    assert [d.source_id for d in docs] == ["S4", "S5", "S6"]
    assert [d.title for d in docs] == ["Candidate 3", "Candidate 4", "Candidate 5"]
    # Candidate 6 must NOT be fetched once 3 primary full-text sources are collected
    assert len(attempted) == 6
    assert all("article-6" not in u for u in attempted)
    # Unusable stub page for article-1 must never poison page_cache
    assert cache.get_page(hits[1].url) is None
    assert cache.get_page(hits[3].url) is not None


async def test_hydrate_prefers_full_text_and_intro_over_thin_snippets_with_deterministic_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _fake_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        # Make earlier candidate slower than later candidate to prove rank ordering is latency-independent
        if "article-0" in url or "article-1" in url:
            await asyncio.sleep(0.03)
            return FetchedPage(text="")
        if "article-2" in url:
            return FetchedPage(text="")
        await asyncio.sleep(0.005)
        return FetchedPage(
            text=f"Complete full-text article for {url} confirming measured laboratory efficiency metrics.",
            published_date="2026-02-01",
        )

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _fake_fetch)

    cache = ResearchCache(Database(tmp_path / "order.db"))
    manager = RetrievalManager(cache=cache, connectors={})
    hits = [
        _make_hit(0, snippet="Search snippet fallback for candidate 0 with sufficient length to be usable.", content_kind="search_snippet"),
        _make_hit(1, snippet="Wikipedia intro extract for candidate 1 with detailed background overview.", content_kind="intro_extract", provider="wikipedia"),
        _make_hit(2, snippet=""),
        _make_hit(3, snippet="Candidate 3 full page."),
    ]

    # max_sources=2: article-3 (full text) + article-1 (intro_extract beats search_snippet),
    # returned in original rank order (rank 1 then rank 3) with contiguous IDs S1, S2!
    docs, _ = await manager.hydrate_sources(hits, max_sources=2, use_cache=False)
    assert [(d.source_id, d.title, d.content_kind) for d in docs] == [
        ("S1", "Candidate 1", "intro_extract"),
        ("S2", "Candidate 3", "full_page"),
    ]


async def test_hydrate_enforces_hard_attempt_and_concurrency_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_flight = 0
    peak_in_flight = 0
    attempts = 0

    async def _slow_failing_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        nonlocal in_flight, peak_in_flight, attempts
        attempts += 1
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        try:
            await asyncio.sleep(0.015)
            return FetchedPage(text="")
        finally:
            in_flight -= 1

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _slow_failing_fetch)

    cache = ResearchCache(Database(tmp_path / "caps.db"))
    manager = RetrievalManager(cache=cache, connectors={})
    many_hits = [_make_hit(i) for i in range(25)]

    # 1. Explicit max_attempts=5 and concurrency=2 strictly respected
    docs, _ = await manager.hydrate_sources(many_hits, max_sources=3, use_cache=False, max_attempts=5, concurrency=2)
    assert docs == []
    assert attempts == 5
    assert peak_in_flight <= 2

    # 2. Default attempt cap bounds retries (never crawls all 25) and default concurrency <= HYDRATION_MAX_CONCURRENCY
    attempts = 0
    peak_in_flight = 0
    docs2, _ = await manager.hydrate_sources(many_hits, max_sources=3, use_cache=False)
    assert docs2 == []
    assert attempts == 7  # max(3*2, 3+4) = 7
    assert peak_in_flight <= HYDRATION_MAX_CONCURRENCY


async def test_pipeline_backfills_stage2_and_stage6_while_preserving_caps_and_no_source_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. All candidates fail -> hydrate_sources returns [] -> pipeline fails closed with Insufficient evidence
    async def _always_empty(_url: str, timeout: float = 12.0) -> FetchedPage:
        return FetchedPage(text="")

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _always_empty)

    class _MinimalPlannerLLM(BaseLLMProvider):
        name = "mock-plan"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2):
            return LLMResponse(
                text=json.dumps({
                    "topic_summary": "Failing fetches",
                    "queries": [{"query": "unfetchable topic", "angle": "Core", "connectors": ["web"]}],
                    "target_clusters": ["Core"],
                }),
                provider=self.name,
                model=self.model,
            )

    class _FailingHitsSearch(BaseSearchConnector):
        name = "duckduckgo"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            return [_make_hit(i, snippet="") for i in range(5)]

    db_empty = Database(tmp_path / "all_fail.db")
    router_empty = LLMRouter(fast_providers=[_MinimalPlannerLLM()], deep_providers=[_MinimalPlannerLLM()], min_interval_seconds=0.0, retry_base_delay=0.0)
    pipeline_empty = ResearchPipeline(
        settings=Settings(evidentia_db_path=str(tmp_path / "all_fail.db")),
        router=router_empty,
        retrieval=RetrievalManager(cache=ResearchCache(db_empty), connectors={"duckduckgo": _FailingHitsSearch()}),
        trace_store=TraceStore(db_empty),
    )
    with pytest.raises(RuntimeError, match="Insufficient evidence"):
        await pipeline_empty.run("All fetches fail", depth="quick", enable_skeptic=False)
    assert router_empty.call_count == 1  # planner only; no synthesis

    # 2. Stage 2 top candidate fails -> backfilled; Stage 6 top tie-breaker fails -> backfilled within cap=3
    async def _selective_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        if "fail-" in url:
            raise TimeoutError("Simulated dead link")
        if "good-a" in url:
            return FetchedPage(
                text="Automaker roadmap targets 2027 pilot rollout for flagship solid-state vehicles in Japan.",
                published_date="2025-11-01",
            )
        if "good-b" in url:
            return FetchedPage(
                text="Analysts project mass-market cost parity no earlier than 2030 due to sulfide yield limits.",
                published_date="2025-12-01",
            )
        if "tb-good" in url:
            return FetchedPage(
                text="Industry filings clarify 2027 is limited pilot while 2030 is mass-market parity across fleets.",
                published_date="2026-01-10",
            )
        return FetchedPage(text="")

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _selective_fetch)

    class _BackfillPipelineLLM(BaseLLMProvider):
        name = "mock-bf"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2):
            sp = system_prompt.lower()
            if "investigative research planner" in sp:
                payload = {
                    "topic_summary": "Solid state timelines",
                    "queries": [{"query": "solid state timeline", "angle": "Timeline", "connectors": ["web"]}],
                    "target_clusters": ["Timeline"],
                }
            elif "atomic fact-extraction engine" in sp:
                if "S1" in user_prompt:
                    payload = {"claims": [{"statement": "Automaker roadmap targets 2027 pilot rollout.", "verbatim_quote": "Automaker roadmap targets 2027 pilot rollout for flagship solid-state vehicles in Japan.", "topic_cluster": "Timeline", "confidence": 0.9}]}
                elif "S2" in user_prompt:
                    payload = {"claims": [{"statement": "Analysts project mass parity no earlier than 2030.", "verbatim_quote": "Analysts project mass-market cost parity no earlier than 2030 due to sulfide yield limits.", "topic_cluster": "Timeline", "confidence": 0.9}]}
                else:
                    payload = {"claims": [{"statement": "2027 is limited pilot while 2030 is mass-market parity.", "verbatim_quote": "Industry filings clarify 2027 is limited pilot while 2030 is mass-market parity across fleets.", "topic_cluster": "Timeline", "confidence": 0.95}]}
            elif "evidence graph & contradiction arbiter" in sp:
                if "PREVIOUSLY DETECTED CONFLICTS" not in user_prompt:
                    payload = {
                        "edges": [{"source_claim_id": "C1", "target_claim_id": "C2", "relation": "contradicts", "rationale": "2027 vs 2030"}],
                        "conflicts": [{
                            "topic": "2027 vs 2030 timeline",
                            "claim_a_ids": ["C1"],
                            "claim_b_ids": ["C2"],
                            "side_a_summary": "2027 rollout",
                            "side_b_summary": "2030 parity",
                            "conflict_type": "methodology_diff",
                            "explanation": "Different milestones",
                            "tie_breaker_query": "tiebreaker 2027 pilot vs 2030 parity",
                            "resolved": False,
                        }],
                    }
                else:
                    payload = {
                        "edges": [{"source_claim_id": "C1", "target_claim_id": "C2", "relation": "contradicts", "rationale": "2027 vs 2030"}],
                        "conflicts": [{
                            "topic": "2027 vs 2030 timeline",
                            "claim_a_ids": ["C1"],
                            "claim_b_ids": ["C2"],
                            "side_a_summary": "2027 pilot",
                            "side_b_summary": "2030 parity",
                            "conflict_type": "methodology_diff",
                            "explanation": "Resolved by filing",
                            "resolution_verdict": "Pilot in 2027, mass parity in 2030.",
                            "resolved": True,
                        }],
                    }
            else:
                payload = {
                    "executive_summary": "Pilot in 2027 [S1], parity in 2030 [S2], reconciled [S3].",
                    "sections": [{
                        "heading": "Timeline",
                        "content_markdown": "Roadmaps target 2027 [S1], analysts expect 2030 [S2], filings clarify both [S3].",
                        "source_ids": ["S1", "S2", "S3"],
                        "claim_ids": ["C1", "C2", "C3"],
                    }],
                }
            return LLMResponse(text=json.dumps(payload), provider=self.name, model=self.model)

    class _MixedStageSearch(BaseSearchConnector):
        def __init__(self, name: str) -> None:
            self.name = name

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            if "tiebreaker" in query:
                return [
                    SearchResult(title="Dead TB 1", url="https://tb1.example.org/fail-tb", snippet="", provider=self.name),
                    SearchResult(title="Good TB 2", url="https://tb2.example.org/tb-good", snippet="", provider=self.name),
                    SearchResult(title="Extra TB 3", url="https://tb3.example.org/tb-good-extra", snippet="", provider=self.name),
                ]
            return [
                SearchResult(title="Dead Initial 1", url="https://init1.example.org/fail-1", snippet="", provider=self.name),
                SearchResult(title="Good A", url="https://init2.example.org/good-a", snippet="", provider=self.name),
                SearchResult(title="Good B", url="https://init3.example.org/good-b", snippet="", provider=self.name),
            ]

    db_ok = Database(tmp_path / "bf_pipeline.db")
    router_ok = LLMRouter(fast_providers=[_BackfillPipelineLLM()], deep_providers=[_BackfillPipelineLLM()], min_interval_seconds=0.0, retry_base_delay=0.0)
    pipeline_ok = ResearchPipeline(
        settings=Settings(evidentia_db_path=str(tmp_path / "bf_pipeline.db"), evidentia_max_sources=3),
        router=router_ok,
        retrieval=RetrievalManager(cache=ResearchCache(db_ok), connectors={"duckduckgo": _MixedStageSearch("duckduckgo")}),
        trace_store=TraceStore(db_ok),
    )

    report = await pipeline_ok.run("Solid state battery timeline", depth="standard", enable_skeptic=False)
    # Cap=3 respected, dead URLs replaced in both Stage 2 and Stage 6, IDs contiguous S1..S3!
    assert len(report.sources) == 3
    assert [(s.source_id, s.title) for s in report.sources] == [
        ("S1", "Good A"),
        ("S2", "Good B"),
        ("S3", "Good TB 2"),
    ]
    assert report.evidence_graph.conflicts[0].resolved is True


async def test_hydrate_survives_cache_read_and_write_errors_without_aborting_backfill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    cache = ResearchCache(Database(tmp_path / "cache_locked.db"))
    orig_get_page = cache.get_page
    orig_set_page = cache.set_page

    def _flaky_get_page(url: str):
        if "article-0" in url:
            raise sqlite3.OperationalError("database is locked")
        return orig_get_page(url)

    def _flaky_set_page(**kwargs):
        if "article-1" in kwargs.get("url", ""):
            raise sqlite3.OperationalError("database is locked")
        return orig_set_page(**kwargs)

    monkeypatch.setattr(cache, "get_page", _flaky_get_page)
    monkeypatch.setattr(cache, "set_page", _flaky_set_page)

    async def _fake_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        if "article-2" in url:
            return FetchedPage(text="")  # failing candidate should still backfill cleanly
        return FetchedPage(
            text=f"Complete retrieved article body for {url} with verified metrics and source data.",
            published_date="2026-02-01",
        )

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _fake_fetch)

    manager = RetrievalManager(cache=cache, connectors={})
    hits = [_make_hit(0), _make_hit(1), _make_hit(2), _make_hit(3)]

    docs, cache_hits = await manager.hydrate_sources(hits, max_sources=3, use_cache=True)
    assert cache_hits == 0
    assert [(d.source_id, d.title) for d in docs] == [
        ("S1", "Candidate 0"),
        ("S2", "Candidate 1"),
        ("S3", "Candidate 3"),
    ]
    assert all(len(d.full_text) >= 40 for d in docs)
    # Candidate 1's write failed, so it is not in cache, yet its fetched text was preserved
    assert orig_get_page(hits[1].url) is None
    assert orig_get_page(hits[3].url) is not None


async def test_hydrate_refetches_when_cached_page_text_is_too_thin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evidentia.models.schemas import AuthorityTier

    cache = ResearchCache(Database(tmp_path / "thin_cache.db"))
    hit = _make_hit(0)
    # Pre-seed page_cache with a thin <40-char page body ("Short page")
    cache.set_page(
        url=hit.url,
        title="Thin Cached Entry",
        domain="domain-0.example.org",
        authority_tier=AuthorityTier.GENERAL_WEB,
        cleaned_text="Short page",
    )

    fetched_urls: list[str] = []
    full_body = (
        "Complete article text retrieved from the live origin with sufficient evidence for claim extraction."
    )

    async def _live_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        fetched_urls.append(url)
        return FetchedPage(text=full_body, published_date="2026-03-01")

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _live_fetch)

    manager = RetrievalManager(cache=cache, connectors={})
    docs, cache_hits = await manager.hydrate_sources([hit], max_sources=2, use_cache=True)

    assert fetched_urls == [hit.url]
    assert cache_hits == 0
    assert len(docs) == 1
    assert docs[0].from_cache is False
    assert docs[0].full_text == full_body
    # Cache should now be updated with the usable full body
    refreshed = cache.get_page(hit.url)
    assert refreshed is not None and refreshed["cleaned_text"] == full_body
