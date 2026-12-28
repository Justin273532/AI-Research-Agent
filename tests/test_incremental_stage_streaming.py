"""Offline regression tests for Stage 4 & Stage 6 incremental streaming and cleanup (M2-10)."""

from __future__ import annotations

import asyncio
import gc
import json
from pathlib import Path
import pytest

from evidentia.config import Settings
from evidentia.engine.pipeline import ResearchPipeline, SEARCH_MAX_CONCURRENCY
from evidentia.llm.base import BaseLLMProvider, LLMResponse
from evidentia.llm.router import LLMRouter
from evidentia.models.events import ProgressEvent
from evidentia.models.schemas import SearchResult
from evidentia.retrieval.base import BaseSearchConnector
from evidentia.retrieval.manager import RetrievalManager, SearchExecutionResult
from evidentia.storage.cache import ResearchCache
from evidentia.storage.database import Database
from evidentia.storage.trace_store import TraceStore


def _make_source_text(tag: str, metric: str) -> str:
    return (
        f"Controlled peer-reviewed study {tag} measured an energy density of {metric} Wh/kg "
        f"across repeated automotive cell prototypes during 2026 validation trials. "
    ) * 4


class _DeterministicStageLLM(BaseLLMProvider):
    """Offline LLM stub driving all 7 stages including Stage 4 skeptic and Stage 6 tie-breakers."""

    name = "deterministic-mock"
    model = "v1"

    def __init__(self, *, conflicts_count: int = 2) -> None:
        self.conflicts_count = conflicts_count
        self.graph_calls = 0

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        if "target_clusters" in system_prompt:
            payload = {
                "topic_summary": "Solid-state battery progress",
                "target_clusters": ["Energy Density", "Commercialization"],
                "queries": [
                    {"query": "initial battery benchmark", "angle": "core", "connectors": ["web"]},
                ],
            }
        elif "verbatim_quote" in system_prompt:
            # Mirror source-specific metric from the provided source text so claims remain deterministic & verified
            if "410 Wh/kg" in user_prompt:
                tag, metric = "stage2-alpha", "410"
            elif "420 Wh/kg" in user_prompt:
                tag, metric = "stage4-slow", "420"
            elif "430 Wh/kg" in user_prompt:
                tag, metric = "stage4-fast", "430"
            elif "440 Wh/kg" in user_prompt:
                tag, metric = "stage6-c1-web", "440"
            elif "450 Wh/kg" in user_prompt:
                tag, metric = "stage6-c1-wiki", "450"
            elif "460 Wh/kg" in user_prompt:
                tag, metric = "stage6-c2-web", "460"
            else:
                tag, metric = "stage6-c2-wiki", "470"
            quote = (
                f"Controlled peer-reviewed study {tag} measured an energy density of {metric} Wh/kg "
                f"across repeated automotive cell prototypes during 2026 validation trials."
            )
            payload = {
                "claims": [
                    {
                        "statement": f"Study {tag} measured {metric} Wh/kg in 2026 cell prototypes.",
                        "verbatim_quote": quote,
                        "topic_cluster": "Energy Density",
                        "confidence": 0.9,
                    }
                ]
            }
        elif "vulnerabilities_noticed" in system_prompt:
            payload = {
                "vulnerabilities_noticed": "Initial sources lack independent cycle-life skepticism.",
                "counter_queries": [
                    {
                        "query": "skeptic slow query",
                        "hypothesis": "Independent labs may report lower energy density.",
                        "connectors": ["web"],
                    },
                    {
                        "query": "skeptic fast query",
                        "hypothesis": "Cycle life degradation may limit commercial timelines.",
                        "connectors": ["web"],
                    },
                ],
            }
        elif "edges" in system_prompt and "conflicts" in system_prompt:
            self.graph_calls += 1
            resolved = self.graph_calls >= 2
            conflicts = [
                {
                    "conflict_id": "K1",
                    "topic": "Cell energy density ceiling",
                    "conflict_type": "unresolved_debate",
                    "claim_a_ids": ["C1"],
                    "claim_b_ids": ["C2"],
                    "side_a_summary": "Prototype tests measured 410 Wh/kg.",
                    "side_b_summary": "Independent labs measured 420 Wh/kg.",
                    "explanation": "Sources disagree on prototype density.",
                    "resolved": resolved,
                    "tie_breaker_query": "tiebreaker conflict one",
                },
            ]
            if self.conflicts_count >= 2:
                conflicts.append(
                    {
                        "conflict_id": "K2",
                        "topic": "Commercial scale-up timeline",
                        "conflict_type": "temporal_shift",
                        "claim_a_ids": ["C1"],
                        "claim_b_ids": ["C3"],
                        "side_a_summary": "Earlier estimates projected 2027.",
                        "side_b_summary": "Updated trials reported 430 Wh/kg in 2026.",
                        "explanation": "Timeline estimates diverge across publication dates.",
                        "resolved": resolved,
                        "tie_breaker_query": "tiebreaker conflict two",
                    }
                )
            payload = {
                "edges": [
                    {
                        "source_claim_id": "C1",
                        "target_claim_id": "C2",
                        "relation": "contradicts",
                        "rationale": "Different prototype metrics.",
                    }
                ],
                "conflicts": conflicts,
            }
        else:
            payload = {
                "executive_summary": "Verified solid-state findings [S1].",
                "sections": [
                    {
                        "heading": "Findings",
                        "content_markdown": "Energy density findings across sources [S1].",
                        "source_ids": ["S1"],
                        "claim_ids": ["C1"],
                    }
                ],
            }
        return LLMResponse(text=json.dumps(payload), provider=self.name, model=self.model)


async def test_stage4_and_stage6_stream_fast_completions_before_slow_tasks_finish(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "staggered_stream.db")
    settings = Settings(
        _env_file=None,
        evidentia_db_path=str(tmp_path / "staggered_stream.db"),
        evidentia_max_sources=10,
    )

    stage4_slow_started = asyncio.Event()
    stage4_release_slow = asyncio.Event()
    stage4_fast_emitted = asyncio.Event()

    stage6_slow_started = asyncio.Event()
    stage6_release_slow = asyncio.Event()
    stage6_fast_emitted_count = 0
    stage6_fast_ready = asyncio.Event()

    emitted_steps: list[tuple[str, str, str]] = []

    async def _on_progress(ev: ProgressEvent) -> None:
        if ev.event_type == "step_logged" and ev.step is not None:
            emitted_steps.append((ev.step.stage, ev.step.action, ev.step.input_summary))
            if ev.step.stage == "skeptic" and ev.step.input_summary == "skeptic fast query":
                stage4_fast_emitted.set()
            if ev.step.stage == "graph" and ev.step.action.startswith("Tie-breaker search"):
                if not (ev.step.provider == "duckduckgo" and ev.step.input_summary == "tiebreaker conflict one"):
                    nonlocal stage6_fast_emitted_count
                    stage6_fast_emitted_count += 1
                    if stage6_fast_emitted_count >= 2:
                        stage6_fast_ready.set()

    class _StaggeredWeb(BaseSearchConnector):
        name = "duckduckgo"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            if query == "initial battery benchmark":
                return [
                    SearchResult(
                        title="Initial Study",
                        url="https://alpha.example.org/init",
                        snippet="Initial summary.",
                        provider=self.name,
                        raw_content=_make_source_text("stage2-alpha", "410"),
                    )
                ]
            if query == "skeptic slow query":
                stage4_slow_started.set()
                await stage4_release_slow.wait()
                return [
                    SearchResult(
                        title="Skeptic Slow",
                        url="https://slow4.example.org/study",
                        snippet="Slow skeptic.",
                        provider=self.name,
                        raw_content=_make_source_text("stage4-slow", "420"),
                    )
                ]
            if query == "skeptic fast query":
                return [
                    SearchResult(
                        title="Skeptic Fast",
                        url="https://fast4.example.org/study",
                        snippet="Fast skeptic.",
                        provider=self.name,
                        raw_content=_make_source_text("stage4-fast", "430"),
                    )
                ]
            if query == "tiebreaker conflict one":
                stage6_slow_started.set()
                await stage6_release_slow.wait()
                return [
                    SearchResult(
                        title="TB1 Web",
                        url="https://tb1web.example.org/study",
                        snippet="TB1 web.",
                        provider=self.name,
                        raw_content=_make_source_text("stage6-c1-web", "440"),
                    )
                ]
            return [
                SearchResult(
                    title="TB2 Web",
                    url="https://tb2web.example.org/study",
                    snippet="TB2 web.",
                    provider=self.name,
                    raw_content=_make_source_text("stage6-c2-web", "460"),
                )
            ]

    class _FastWiki(BaseSearchConnector):
        name = "wikipedia"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            if query == "tiebreaker conflict one":
                return [
                    SearchResult(
                        title="TB1 Wiki",
                        url="https://tb1wiki.example.org/study",
                        snippet="TB1 wiki.",
                        provider=self.name,
                        raw_content=_make_source_text("stage6-c1-wiki", "450"),
                    )
                ]
            return [
                SearchResult(
                    title="TB2 Wiki",
                    url="https://tb2wiki.example.org/study",
                    snippet="TB2 wiki.",
                    provider=self.name,
                    raw_content=_make_source_text("stage6-c2-wiki", "470"),
                )
            ]

    llm = _DeterministicStageLLM(conflicts_count=2)
    router = LLMRouter(fast_providers=[llm], deep_providers=[llm], min_interval_seconds=0.0, retry_base_delay=0.0)
    pipeline = ResearchPipeline(
        settings=settings,
        router=router,
        retrieval=RetrievalManager(
            cache=ResearchCache(db),
            connectors={"duckduckgo": _StaggeredWeb(), "wikipedia": _FastWiki()},
        ),
        trace_store=TraceStore(db),
    )

    run_task = asyncio.create_task(
        pipeline.run("Solid-state battery progress", depth="standard", use_cache=False, enable_skeptic=True, on_progress=_on_progress)
    )

    # Stage 4: fast counter-search MUST emit progress BEFORE slow counter-search is released!
    await asyncio.wait_for(stage4_slow_started.wait(), timeout=3.0)
    await asyncio.wait_for(stage4_fast_emitted.wait(), timeout=2.0)
    assert not stage4_release_slow.is_set()
    stage4_release_slow.set()

    # Stage 6: fast tie-breaker queries (across provider & second conflict) MUST emit BEFORE slow tie-breaker is released!
    await asyncio.wait_for(stage6_slow_started.wait(), timeout=3.0)
    await asyncio.wait_for(stage6_fast_ready.wait(), timeout=2.0)
    assert not stage6_release_slow.is_set()
    stage6_release_slow.set()

    report = await asyncio.wait_for(run_task, timeout=5.0)
    assert report.metrics.search_queries_total == 7  # 1 (Stage 2) + 2 (Stage 4) + 4 (Stage 6)

    # Verify planned ordering was preserved even though fast queries arrived before slow queries
    urls_in_order = [(s.source_id, s.url) for s in report.sources]
    assert urls_in_order[:3] == [
        ("S1", "https://alpha.example.org/init"),
        ("S2", "https://slow4.example.org/study"),
        ("S3", "https://fast4.example.org/study"),
    ]
    # Stage 6 hydration cap is min(3, remaining_slots), preserving planned tie-breaker order
    assert urls_in_order[3:] == [
        ("S4", "https://tb1web.example.org/study"),
        ("S5", "https://tb1wiki.example.org/study"),
        ("S6", "https://tb2web.example.org/study"),
    ]


async def test_reversed_latency_order_produces_identical_sources_claims_and_graph(
    tmp_path: Path,
) -> None:
    async def _run_with_schedule(run_label: str, delays: dict[tuple[str, str], float]):
        db = Database(tmp_path / f"determinism_{run_label}.db")
        settings = Settings(
            _env_file=None,
            evidentia_db_path=str(tmp_path / f"determinism_{run_label}.db"),
            evidentia_max_sources=10,
        )
        arrival_order: list[tuple[str, str, str]] = []

        async def _on_progress(ev: ProgressEvent) -> None:
            if ev.event_type == "step_logged" and ev.step is not None:
                if ev.step.action.startswith(("Counter-search", "Tie-breaker search")):
                    arrival_order.append((ev.step.stage, ev.step.provider, ev.step.input_summary))

        class _DelayedWeb(BaseSearchConnector):
            name = "duckduckgo"

            async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
                delay = delays.get((self.name, query), 0.0)
                if delay > 0:
                    await asyncio.sleep(delay)
                mapping = {
                    "initial battery benchmark": ("https://alpha.example.org/init", "stage2-alpha", "410"),
                    "skeptic slow query": ("https://slow4.example.org/study", "stage4-slow", "420"),
                    "skeptic fast query": ("https://fast4.example.org/study", "stage4-fast", "430"),
                    "tiebreaker conflict one": ("https://tb1web.example.org/study", "stage6-c1-web", "440"),
                    "tiebreaker conflict two": ("https://tb2web.example.org/study", "stage6-c2-web", "460"),
                }
                url, tag, metric = mapping[query]
                return [
                    SearchResult(
                        title=tag,
                        url=url,
                        snippet=f"Snippet {tag}",
                        provider=self.name,
                        raw_content=_make_source_text(tag, metric),
                    )
                ]

        class _DelayedWiki(BaseSearchConnector):
            name = "wikipedia"

            async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
                delay = delays.get((self.name, query), 0.0)
                if delay > 0:
                    await asyncio.sleep(delay)
                if query == "tiebreaker conflict one":
                    url, tag, metric = ("https://tb1wiki.example.org/study", "stage6-c1-wiki", "450")
                else:
                    url, tag, metric = ("https://tb2wiki.example.org/study", "stage6-c2-wiki", "470")
                return [
                    SearchResult(
                        title=tag,
                        url=url,
                        snippet=f"Snippet {tag}",
                        provider=self.name,
                        raw_content=_make_source_text(tag, metric),
                    )
                ]

        llm = _DeterministicStageLLM(conflicts_count=2)
        router = LLMRouter(fast_providers=[llm], deep_providers=[llm], min_interval_seconds=0.0, retry_base_delay=0.0)
        pipeline = ResearchPipeline(
            settings=settings,
            router=router,
            retrieval=RetrievalManager(
                cache=ResearchCache(db),
                connectors={"duckduckgo": _DelayedWeb(), "wikipedia": _DelayedWiki()},
            ),
            trace_store=TraceStore(db),
        )
        report = await pipeline.run(
            "Solid-state battery progress",
            depth="standard",
            use_cache=False,
            enable_skeptic=True,
            on_progress=_on_progress,
        )
        return report, arrival_order

    report_a, arrival_a = await _run_with_schedule(
        "a",
        {
            ("duckduckgo", "skeptic slow query"): 0.0,
            ("duckduckgo", "skeptic fast query"): 0.06,
            ("duckduckgo", "tiebreaker conflict one"): 0.0,
            ("wikipedia", "tiebreaker conflict one"): 0.04,
            ("duckduckgo", "tiebreaker conflict two"): 0.08,
            ("wikipedia", "tiebreaker conflict two"): 0.12,
        },
    )
    report_b, arrival_b = await _run_with_schedule(
        "b",
        {
            ("duckduckgo", "skeptic slow query"): 0.06,
            ("duckduckgo", "skeptic fast query"): 0.0,
            ("duckduckgo", "tiebreaker conflict one"): 0.12,
            ("wikipedia", "tiebreaker conflict one"): 0.08,
            ("duckduckgo", "tiebreaker conflict two"): 0.04,
            ("wikipedia", "tiebreaker conflict two"): 0.0,
        },
    )

    # Live streaming arrival order genuinely reversed between Run A and Run B
    assert arrival_a != arrival_b
    # Yet final sources, IDs, claims, evidence graph, and metrics are 100% deterministic
    assert [(s.source_id, s.url) for s in report_a.sources] == [(s.source_id, s.url) for s in report_b.sources]
    assert [(c.claim_id, c.source_id, c.statement) for c in report_a.evidence_graph.claims] == [
        (c.claim_id, c.source_id, c.statement) for c in report_b.evidence_graph.claims
    ]
    assert [(e.source_claim_id, e.target_claim_id, e.relation) for e in report_a.evidence_graph.edges] == [
        (e.source_claim_id, e.target_claim_id, e.relation) for e in report_b.evidence_graph.edges
    ]
    assert [(k.conflict_id, k.topic, k.resolved) for k in report_a.evidence_graph.conflicts] == [
        (k.conflict_id, k.topic, k.resolved) for k in report_b.evidence_graph.conflicts
    ]
    assert report_a.metrics.search_queries_total == report_b.metrics.search_queries_total == 7


async def test_streaming_stage4_and_stage6_never_bypass_source_budget(tmp_path: Path) -> None:
    db = Database(tmp_path / "budget_cap.db")
    settings = Settings(
        _env_file=None,
        evidentia_db_path=str(tmp_path / "budget_cap.db"),
        evidentia_max_sources=4,
    )

    class _AbundantWeb(BaseSearchConnector):
        name = "duckduckgo"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            slug = query.replace(" ", "-")
            return [
                SearchResult(
                    title=f"{slug}-{i}",
                    url=f"https://{slug}-{i}.example.org/study",
                    snippet=f"Snippet {slug}-{i}",
                    provider=self.name,
                    raw_content=_make_source_text("stage2-alpha", "410"),
                )
                for i in range(3)
            ]

    class _AbundantWiki(BaseSearchConnector):
        name = "wikipedia"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            slug = query.replace(" ", "-")
            return [
                SearchResult(
                    title=f"wiki-{slug}-{i}",
                    url=f"https://wiki-{slug}-{i}.example.org/study",
                    snippet=f"Wiki {slug}-{i}",
                    provider=self.name,
                    raw_content=_make_source_text("stage6-c1-wiki", "450"),
                )
                for i in range(2)
            ]

    llm = _DeterministicStageLLM(conflicts_count=2)
    router = LLMRouter(fast_providers=[llm], deep_providers=[llm], min_interval_seconds=0.0, retry_base_delay=0.0)
    pipeline = ResearchPipeline(
        settings=settings,
        router=router,
        retrieval=RetrievalManager(
            cache=ResearchCache(db),
            connectors={"duckduckgo": _AbundantWeb(), "wikipedia": _AbundantWiki()},
        ),
        trace_store=TraceStore(db),
    )

    report = await pipeline.run("Solid-state battery progress", depth="standard", use_cache=False, enable_skeptic=True)
    assert len(report.sources) <= 4
    assert [s.source_id for s in report.sources] == [f"S{i}" for i in range(1, len(report.sources) + 1)]


@pytest.mark.parametrize("target_stage", ["stage4", "stage6"])
async def test_stage4_and_stage6_cancellation_drains_pending_tasks_without_stray_exceptions(
    tmp_path: Path, target_stage: str
) -> None:
    loop = asyncio.get_running_loop()
    stray_exceptions: list[dict] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: stray_exceptions.append(ctx))

    try:
        db = Database(tmp_path / f"cancel_{target_stage}.db")
        settings = Settings(_env_file=None, evidentia_db_path=str(tmp_path / f"cancel_{target_stage}.db"))

        slow_entered = asyncio.Event()
        slow_cancelled = asyncio.Event()
        fast_done = asyncio.Event()

        class _CancellableWeb(BaseSearchConnector):
            name = "duckduckgo"

            async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
                if query == "initial battery benchmark":
                    return [
                        SearchResult(
                            title="Init",
                            url="https://init.example.org/doc",
                            snippet="Init.",
                            provider=self.name,
                            raw_content=_make_source_text("stage2-alpha", "410"),
                        )
                    ]
                if target_stage == "stage4" and query == "skeptic slow query":
                    slow_entered.set()
                    try:
                        await asyncio.sleep(5.0)
                    except asyncio.CancelledError:
                        slow_cancelled.set()
                        raise
                if target_stage == "stage4" and query == "skeptic fast query":
                    fast_done.set()
                    return [
                        SearchResult(
                            title="Fast4",
                            url="https://fast4.example.org/doc",
                            snippet="Fast4.",
                            provider=self.name,
                            raw_content=_make_source_text("stage4-fast", "430"),
                        )
                    ]
                if target_stage == "stage6" and query == "tiebreaker conflict one":
                    slow_entered.set()
                    try:
                        await asyncio.sleep(5.0)
                    except asyncio.CancelledError:
                        slow_cancelled.set()
                        raise
                if target_stage == "stage6" and query == "tiebreaker conflict two":
                    fast_done.set()
                return [
                    SearchResult(
                        title=query,
                        url=f"https://{query.replace(' ', '-')}.example.org/doc",
                        snippet=query,
                        provider=self.name,
                        raw_content=_make_source_text("stage4-slow", "420"),
                    )
                ]

        class _FastWiki(BaseSearchConnector):
            name = "wikipedia"

            async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
                return [
                    SearchResult(
                        title=f"wiki-{query}",
                        url=f"https://wiki-{query.replace(' ', '-')}.example.org/doc",
                        snippet="Wiki",
                        provider=self.name,
                        raw_content=_make_source_text("stage6-c1-wiki", "450"),
                    )
                ]

        llm = _DeterministicStageLLM(conflicts_count=2)
        router = LLMRouter(fast_providers=[llm], deep_providers=[llm], min_interval_seconds=0.0, retry_base_delay=0.0)
        pipeline = ResearchPipeline(
            settings=settings,
            router=router,
            retrieval=RetrievalManager(
                cache=ResearchCache(db),
                connectors={"duckduckgo": _CancellableWeb(), "wikipedia": _FastWiki()},
            ),
            trace_store=TraceStore(db),
        )

        run_task = asyncio.create_task(
            pipeline.run("Cancel mid stage", depth="standard", use_cache=False, enable_skeptic=True)
        )
        await asyncio.wait_for(slow_entered.wait(), timeout=3.0)
        await asyncio.wait_for(fast_done.wait(), timeout=2.0)

        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(run_task, timeout=1.0)

        # Pending sibling task must ALREADY be cancelled and drained before pipeline.run returned
        assert slow_cancelled.is_set()
        gc.collect()
        await asyncio.sleep(0)
        assert stray_exceptions == []
    finally:
        loop.set_exception_handler(prev_handler)


async def test_streaming_failure_cancels_and_drains_siblings_with_zero_stray_exceptions(
    tmp_path: Path,
) -> None:
    loop = asyncio.get_running_loop()
    stray_exceptions: list[dict] = []
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: stray_exceptions.append(ctx))

    try:
        db = Database(tmp_path / "fail_drain.db")
        settings = Settings(_env_file=None, evidentia_db_path=str(tmp_path / "fail_drain.db"))

        sibling_entered = asyncio.Event()
        sibling_cancelled = asyncio.Event()
        second_failing_task_done = asyncio.Event()

        class _FailingRetrieval(RetrievalManager):
            async def search_one(self, provider: str, query: str, *, max_results: int = 4, use_cache: bool = True):
                if query == "initial battery benchmark":
                    return SearchExecutionResult(
                        provider,
                        query,
                        [
                            SearchResult(
                                title="Init",
                                url="https://init.example.org/doc",
                                snippet="Init.",
                                provider=provider,
                                raw_content=_make_source_text("stage2-alpha", "410"),
                            )
                        ],
                        False,
                        1,
                    )
                if query == "skeptic slow query":
                    sibling_entered.set()
                    try:
                        await asyncio.sleep(5.0)
                    except asyncio.CancelledError:
                        sibling_cancelled.set()
                        second_failing_task_done.set()
                        raise RuntimeError("secondary cleanup error that must be drained, not stray")
                # Fast query fails unexpectedly right after sibling enters
                await asyncio.wait_for(sibling_entered.wait(), timeout=2.0)
                raise RuntimeError("primary unexpected search failure")

        class _NoopConn(BaseSearchConnector):
            name = "duckduckgo"

            async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
                return []

        llm = _DeterministicStageLLM(conflicts_count=1)
        router = LLMRouter(fast_providers=[llm], deep_providers=[llm], min_interval_seconds=0.0, retry_base_delay=0.0)
        pipeline = ResearchPipeline(
            settings=settings,
            router=router,
            retrieval=_FailingRetrieval(cache=ResearchCache(db), connectors={"duckduckgo": _NoopConn()}),
            trace_store=TraceStore(db),
        )

        with pytest.raises(RuntimeError, match="primary unexpected search failure"):
            await pipeline.run("Failure drain check", depth="quick", use_cache=False, enable_skeptic=True)

        assert sibling_cancelled.is_set()
        assert second_failing_task_done.is_set()
        gc.collect()
        await asyncio.sleep(0)
        assert stray_exceptions == []
    finally:
        loop.set_exception_handler(prev_handler)


async def test_streaming_search_enforces_bounded_concurrency_and_plan_order(tmp_path: Path) -> None:
    db = Database(tmp_path / "bounded_conc.db")
    settings = Settings(_env_file=None, evidentia_db_path=str(tmp_path / "bounded_conc.db"))

    active = 0
    peak_active = 0

    class _BoundedRetrieval(RetrievalManager):
        async def search_one(self, provider: str, query: str, *, max_results: int = 4, use_cache: bool = True):
            nonlocal active, peak_active
            active += 1
            peak_active = max(peak_active, active)
            try:
                # Reverse duration by query number so later items finish earlier
                idx = int(query.split("-")[-1])
                await asyncio.sleep(0.01 * (8 - idx))
                return SearchExecutionResult(
                    provider,
                    query,
                    [
                        SearchResult(
                            title=query,
                            url=f"https://{query}.example.org/doc",
                            snippet=query,
                            provider=provider,
                            raw_content=_make_source_text("stage2-alpha", "410"),
                        )
                    ],
                    False,
                    5,
                )
            finally:
                active -= 1

    from evidentia.cancellation import RunCancelController
    from evidentia.engine.pipeline import _ScheduledSearch

    llm = _DeterministicStageLLM(conflicts_count=1)
    router = LLMRouter(fast_providers=[llm], deep_providers=[llm], min_interval_seconds=0.0, retry_base_delay=0.0)
    pipeline = ResearchPipeline(
        settings=settings,
        router=router,
        retrieval=_BoundedRetrieval(cache=ResearchCache(db), connectors={}),
        trace_store=TraceStore(db),
    )

    specs = [_ScheduledSearch(provider="duckduckgo", query=f"q-{i}", max_results=2) for i in range(8)]
    seen_order: list[str] = []

    async def _on_res(_idx: int, spec: _ScheduledSearch, _ex: SearchExecutionResult) -> None:
        seen_order.append(spec.query)

    ordered = await pipeline._execute_streaming_searches(
        specs,
        use_cache=False,
        cancel_event=RunCancelController(),
        on_result=_on_res,
    )

    assert peak_active <= SEARCH_MAX_CONCURRENCY
    assert peak_active == SEARCH_MAX_CONCURRENCY
    assert [ex.query for ex in ordered] == [f"q-{i}" for i in range(8)]
    assert seen_order != [f"q-{i}" for i in range(8)]
