"""Main Async Research State Machine orchestrating all EVIDENTIA stages.

Stages:
1. Research Planner (topic -> orthogonal sub-queries & connectors)
2. Multi-Source Cached Search & Parallel Content Hydration
3. Atomic Claim Extraction + Deterministic Verbatim Quote Verification
4. Adversarial Red-Team Skeptic (counter-queries + contrary evidence extraction)
5. Signed Evidence Graph Construction & Contradiction Detection
6. Primary-Source Tie-Breaker Search (if unresolved high-stakes conflicts exist)
7. Grounded Report Compilation + Trace Persistence in SQLite
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import inspect
import threading
import time
import uuid

from evidentia.cancellation import (
    RunCancelController,
    cancellation_scope,
    is_cancelled,
    raise_if_cancelled,
)
from evidentia.config import DEPTH_MAX_SOURCES, Settings
from evidentia.engine.claim_extractor import extract_claims_batch
from evidentia.engine.evidence_graph import build_evidence_graph
from evidentia.engine.planner import create_research_plan
from evidentia.engine.skeptic import generate_skeptic_queries
from evidentia.engine.synthesizer import render_report_markdown, synthesize_report_sections
from evidentia.llm.router import LLMRouter
from evidentia.models.events import ProgressCallback, ProgressCounters, ProgressEvent
from evidentia.models.schemas import (
    AtomicClaim,
    ConflictDossier,
    ConflictType,
    EvidenceGraph,
    ResearchReport,
    ResearchStep,
    RunMetrics,
    SearchResult,
    SourceDocument,
)
from evidentia.retrieval.manager import RetrievalManager, SearchExecutionResult, rank_search_hits
from evidentia.storage.cache import ResearchCache, canonicalize_url
from evidentia.storage.database import Database
from evidentia.storage.trace_store import TraceStore

# Hard ceiling on concurrent search executions per pipeline stage (prevents uncontrolled fan-out).
SEARCH_MAX_CONCURRENCY = 4


@dataclass(frozen=True)
class _ScheduledSearch:
    """One planned search task preserving its deterministic plan index and display label."""

    provider: str
    query: str
    max_results: int
    label: str = ""


class ResearchPipeline:
    """End-to-end Evidence-Graph research engine shared by both CLI and FastAPI GUI."""

    def __init__(
        self,
        *,
        settings: Settings,
        router: LLMRouter,
        retrieval: RetrievalManager,
        trace_store: TraceStore,
    ) -> None:
        self.settings = settings
        self.router = router
        self.retrieval = retrieval
        self.trace_store = trace_store

    @classmethod
    def from_settings(cls, settings: Settings) -> "ResearchPipeline":
        db = Database.for_path(settings.db_path)
        cache = ResearchCache(db, ttl_hours=settings.evidentia_cache_ttl_hours)
        trace_store = TraceStore(db)
        router = LLMRouter.from_settings(settings)
        retrieval = RetrievalManager.from_settings(settings, cache)
        return cls(
            settings=settings,
            router=router,
            retrieval=retrieval,
            trace_store=trace_store,
        )

    async def _emit(self, callback: ProgressCallback | None, event: ProgressEvent) -> None:
        if callback is None:
            return
        res = callback(event)
        if inspect.isawaitable(res):
            await res

    async def _execute_streaming_searches(
        self,
        specs: list[_ScheduledSearch],
        *,
        use_cache: bool,
        cancel_event: RunCancelController,
        on_result: Callable[[int, _ScheduledSearch, SearchExecutionResult], Awaitable[None]],
        max_concurrency: int = SEARCH_MAX_CONCURRENCY,
    ) -> list[SearchExecutionResult]:
        """Run planned searches with bounded concurrency, streaming completions live in arrival order.

        Returns results strictly in original planned order so downstream ranking, source IDs,
        and evidence graphs stay deterministic regardless of network timing. Cancels and drains
        all pending tasks on error or cancellation so no orphaned tasks or unretrieved exceptions
        remain.
        """
        if not specs:
            return []
        raise_if_cancelled(cancel_event)

        sem = asyncio.Semaphore(max(1, max_concurrency))

        async def _run_one(
            idx: int, spec: _ScheduledSearch
        ) -> tuple[int, _ScheduledSearch, SearchExecutionResult]:
            raise_if_cancelled(cancel_event)
            async with sem:
                raise_if_cancelled(cancel_event)
                ex = await self.retrieval.search_one(
                    spec.provider,
                    spec.query,
                    max_results=spec.max_results,
                    use_cache=use_cache,
                )
                raise_if_cancelled(cancel_event)
                return idx, spec, ex

        tasks: list[asyncio.Task[tuple[int, _ScheduledSearch, SearchExecutionResult]]] = []
        results_by_idx: dict[int, SearchExecutionResult] = {}
        try:
            for idx, spec in enumerate(specs):
                tasks.append(asyncio.create_task(_run_one(idx, spec)))
            for completed in asyncio.as_completed(tasks):
                idx, spec, ex = await completed
                raise_if_cancelled(cancel_event)
                results_by_idx[idx] = ex
                await on_result(idx, spec, ex)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            if tasks:
                drain_future = asyncio.ensure_future(
                    asyncio.gather(*tasks, return_exceptions=True)
                )
                drain_future.add_done_callback(
                    lambda fut: fut.exception() if not fut.cancelled() else None
                )
                while not drain_future.done():
                    try:
                        await asyncio.shield(drain_future)
                    except asyncio.CancelledError:
                        continue
            raise

        return [results_by_idx[i] for i in range(len(specs))]

    async def run(
        self,
        topic: str,
        *,
        depth: str = "standard",
        use_cache: bool = True,
        enable_skeptic: bool | None = None,
        on_progress: ProgressCallback | None = None,
        run_id: str | None = None,
        cancel_event: RunCancelController | threading.Event | None = None,
    ) -> ResearchReport:
        """Execute a complete auditable research run and persist it to SQLite."""
        with cancellation_scope(cancel_event, ensure=True) as controller:
            assert controller is not None
            try:
                return await self._run_scoped(
                    topic,
                    depth=depth,
                    use_cache=use_cache,
                    enable_skeptic=enable_skeptic,
                    on_progress=on_progress,
                    run_id=run_id,
                    controller=controller,
                )
            except asyncio.CancelledError:
                controller.try_request_cancel()
                raise

    async def _run_scoped(
        self,
        topic: str,
        *,
        depth: str,
        use_cache: bool,
        enable_skeptic: bool | None,
        on_progress: ProgressCallback | None,
        run_id: str | None,
        controller: RunCancelController,
    ) -> ResearchReport:
        cancel_event = controller
        raise_if_cancelled(cancel_event)
        run_id = run_id or f"run_{uuid.uuid4().hex[:8]}"
        t0 = time.perf_counter()
        # Scope usage counters strictly to this run while sharing the provider quota throttle.
        run_router = self.router.scoped()

        steps: list[ResearchStep] = []
        sources: list[SourceDocument] = []
        claims: list[AtomicClaim] = []
        current_conflicts: list[ConflictDossier] = []
        skeptic_enabled = (
            self.settings.evidentia_enable_skeptic if enable_skeptic is None else enable_skeptic
        )
        max_sources = self.settings.effective_max_sources(depth)
        search_queries_total = 0
        search_cache_hits = 0
        page_cache_hits = 0

        def _progress_counters() -> ProgressCounters:
            return ProgressCounters(
                searches=search_queries_total,
                sources=len(sources),
                claims=len(claims),
                conflicts=len(current_conflicts),
            )

        async def _emit_conflicts_snapshot(
            graph_conflicts: list[ConflictDossier],
            *,
            updated: bool = False,
        ) -> None:
            nonlocal current_conflicts
            current_conflicts = list(graph_conflicts)
            # Emit the authoritative snapshot FIRST so live UI replaces stale conflict IDs and
            # updates `counters.conflicts` atomically before any per-conflict compatibility events.
            await self._emit(
                on_progress,
                ProgressEvent(
                    run_id=run_id,
                    event_type="conflicts_updated",
                    stage="graph",
                    message=(
                        f"{len(current_conflicts)} source disagreement(s) tracked"
                        if current_conflicts
                        else "No unresolved source disagreements"
                    ),
                    payload={"conflicts": [c.model_dump() for c in current_conflicts]},
                    counters=_progress_counters(),
                ),
            )
            prefix = "Updated Conflict" if updated else "Conflict"
            for conflict in current_conflicts:
                await self._emit(
                    on_progress,
                    ProgressEvent(
                        run_id=run_id,
                        event_type="conflict_found",
                        stage="graph",
                        message=f"{prefix} [{conflict.conflict_type.value}]: {conflict.topic}",
                        payload=conflict.model_dump(),
                        counters=_progress_counters(),
                    ),
                )

        async def record_step(
            stage: str,
            action: str,
            input_summary: str,
            output_summary: str,
            *,
            provider: str = "",
            cache_hit: bool = False,
            duration_ms: int = 0,
            metadata: dict | None = None,
        ) -> ResearchStep:
            step = ResearchStep(
                step_index=len(steps) + 1,
                stage=stage,
                action=action,
                input_summary=input_summary,
                output_summary=output_summary,
                provider=provider,
                cache_hit=cache_hit,
                duration_ms=duration_ms,
                metadata=metadata or {},
            )
            steps.append(step)
            await self._emit(
                on_progress,
                ProgressEvent(
                    run_id=run_id,
                    event_type="step_logged",
                    stage=stage,
                    message=f"{action}: {output_summary}",
                    step=step,
                    counters=_progress_counters(),
                ),
            )
            return step

        # ======================================================================
        # STAGE 1: Research Planning
        # ======================================================================
        raise_if_cancelled(cancel_event)
        await self._emit(
            on_progress,
            ProgressEvent(
                run_id=run_id,
                event_type="stage_start",
                stage="planner",
                message="Decomposing topic into research angles...",
                counters=_progress_counters(),
            ),
        )
        s_start = time.perf_counter()
        plan, plan_resp = await create_research_plan(run_router, topic, depth=depth)
        raise_if_cancelled(cancel_event)
        await record_step(
            stage="planner",
            action="Decompose research plan",
            input_summary=topic,
            output_summary=f"{len(plan.queries)} queries across {len(plan.target_clusters)} themes",
            provider=f"{plan_resp.provider}:{plan_resp.model}",
            duration_ms=int((time.perf_counter() - s_start) * 1000),
            metadata={"queries": [q.model_dump() for q in plan.queries], "clusters": plan.target_clusters},
        )

        # ======================================================================
        # STAGE 2: Parallel Multi-Source Cached Search + Hydration
        # ======================================================================
        raise_if_cancelled(cancel_event)
        await self._emit(
            on_progress,
            ProgressEvent(
                run_id=run_id,
                event_type="stage_start",
                stage="search",
                message="Searching multi-source connectors (with SQLite cache)...",
                counters=_progress_counters(),
            ),
        )
        primary_web = self.retrieval.primary_web_provider()

        stage2_specs: list[_ScheduledSearch] = []
        for pq in plan.queries:
            for conn in pq.connectors:
                provider = primary_web if conn == "web" else conn
                stage2_specs.append(
                    _ScheduledSearch(provider=provider, query=pq.query, max_results=3)
                )

        async def _on_stage2_result(
            _idx: int, _spec: _ScheduledSearch, ex: SearchExecutionResult
        ) -> None:
            nonlocal search_queries_total, search_cache_hits
            search_queries_total += 1
            if ex.cache_hit:
                search_cache_hits += 1
            await record_step(
                stage="search",
                action=f"Search [{ex.provider}]",
                input_summary=ex.query,
                output_summary=f"{len(ex.results)} hits" + (f" (err: {ex.error})" if ex.error else ""),
                provider=ex.provider,
                cache_hit=ex.cache_hit,
                duration_ms=ex.duration_ms,
            )

        stage2_execs = await self._execute_streaming_searches(
            stage2_specs,
            use_cache=use_cache,
            cancel_event=controller,
            on_result=_on_stage2_result,
        )

        raise_if_cancelled(cancel_event)
        all_hits = rank_search_hits([ex.results for ex in stage2_execs])

        # Hydrate & clean top unique sources (explicit `extract` reading stage)
        await self._emit(
            on_progress,
            ProgressEvent(
                run_id=run_id,
                event_type="stage_start",
                stage="extract",
                message="Reading and cleaning source pages...",
                counters=_progress_counters(),
            ),
        )
        h_start = time.perf_counter()
        initial_cap = min(max_sources, max(3, max_sources - (3 if skeptic_enabled else 0)))
        sources, p_hits = await self.retrieval.hydrate_sources(
            all_hits, max_sources=initial_cap, use_cache=use_cache
        )
        raise_if_cancelled(cancel_event)
        page_cache_hits += p_hits
        await record_step(
            stage="extract",
            action="Fetch & clean unique sources",
            input_summary=f"{len(all_hits)} raw search hits",
            output_summary=f"{len(sources)} clean sources ({p_hits} from page cache)",
            cache_hit=p_hits > 0,
            duration_ms=int((time.perf_counter() - h_start) * 1000),
        )

        # ======================================================================
        # STAGE 3: Atomic Claim Extraction + Verbatim Quote Verification
        # ======================================================================
        raise_if_cancelled(cancel_event)
        await self._emit(
            on_progress,
            ProgressEvent(
                run_id=run_id,
                event_type="stage_start",
                stage="claims",
                message="Extracting atomic claims & verifying exact source quotes...",
                counters=_progress_counters(),
            ),
        )
        c_start = time.perf_counter()
        claim_batch = await extract_claims_batch(
            run_router,
            topic,
            sources,
            plan.target_clusters,
            concurrency=2,
            max_claims_per_source=4,
        )
        raise_if_cancelled(cancel_event)
        claims = list(claim_batch.claims)
        verified_initial = sum(1 for c in claims if c.quote_verified)
        err_note = f" ({len(claim_batch.errors)} sources failed)" if claim_batch.errors else ""
        await record_step(
            stage="claims",
            action="Decompose atomic claims",
            input_summary=f"{len(sources)} source documents",
            output_summary=f"{len(claims)} claims extracted ({verified_initial} verbatim quotes verified){err_note}",
            provider=", ".join(claim_batch.providers_used),
            duration_ms=int((time.perf_counter() - c_start) * 1000),
            metadata={"errors": [{"source_id": sid, "error": msg} for sid, msg in claim_batch.errors]},
        )

        # ======================================================================
        # STAGE 4: Adversarial Red-Team Skeptic Loop
        # ======================================================================
        raise_if_cancelled(cancel_event)
        if skeptic_enabled and claims:
            await self._emit(
                on_progress,
                ProgressEvent(
                    run_id=run_id,
                    event_type="stage_start",
                    stage="skeptic",
                    message="Red-Team Skeptic hunting for counter-evidence & disagreements...",
                    counters=_progress_counters(),
                ),
            )
            sk_start = time.perf_counter()
            skeptic_plan, sk_resp = await generate_skeptic_queries(
                run_router, topic, claims, max_queries=2
            )
            raise_if_cancelled(cancel_event)
            await record_step(
                stage="skeptic",
                action="Generate adversarial counter-queries",
                input_summary=f"Challenging {len(claims)} initial claims",
                output_summary=f"{len(skeptic_plan.counter_queries)} counter-queries: {skeptic_plan.vulnerabilities_noticed[:120]}",
                provider=f"{sk_resp.provider}:{sk_resp.model}" if sk_resp else "",
                duration_ms=int((time.perf_counter() - sk_start) * 1000),
            )

            if skeptic_plan.counter_queries:
                sk_specs: list[_ScheduledSearch] = []
                for sq in skeptic_plan.counter_queries:
                    for conn in sq.connectors:
                        provider = primary_web if conn == "web" else conn
                        sk_specs.append(
                            _ScheduledSearch(provider=provider, query=sq.query, max_results=2)
                        )

                async def _on_skeptic_result(
                    _idx: int, _spec: _ScheduledSearch, ex: SearchExecutionResult
                ) -> None:
                    nonlocal search_queries_total, search_cache_hits
                    search_queries_total += 1
                    if ex.cache_hit:
                        search_cache_hits += 1
                    await record_step(
                        stage="skeptic",
                        action=f"Counter-search [{ex.provider}]",
                        input_summary=ex.query,
                        output_summary=f"{len(ex.results)} counter-hits" + (f" (err: {ex.error})" if ex.error else ""),
                        provider=ex.provider,
                        cache_hit=ex.cache_hit,
                        duration_ms=ex.duration_ms,
                    )

                sk_execs = await self._execute_streaming_searches(
                    sk_specs,
                    use_cache=use_cache,
                    cancel_event=controller,
                    on_result=_on_skeptic_result,
                )
                raise_if_cancelled(cancel_event)
                sk_groups: list[list[SearchResult]] = [ex.results for ex in sk_execs]

                existing_urls = {canonicalize_url(s.url) for s in sources}
                # Respect the depth's source budget (slots were reserved for the skeptic above)
                remaining_slots = max(0, max_sources - len(sources))
                new_sources: list[SourceDocument] = []
                if remaining_slots > 0:
                    raise_if_cancelled(cancel_event)
                    sk_h_start = time.perf_counter()
                    new_sources, sk_p_hits = await self.retrieval.hydrate_sources(
                        rank_search_hits(sk_groups),
                        max_sources=remaining_slots,
                        use_cache=use_cache,
                        existing_urls=existing_urls,
                        start_index=len(sources) + 1,
                    )
                    raise_if_cancelled(cancel_event)
                    page_cache_hits += sk_p_hits
                    if new_sources:
                        sources.extend(new_sources)
                        await record_step(
                            stage="skeptic",
                            action="Fetch counter-evidence sources",
                            input_summary=f"{sum(len(g) for g in sk_groups)} counter-search hits",
                            output_summary=f"+{len(new_sources)} skeptical sources ({sk_p_hits} from page cache)",
                            cache_hit=sk_p_hits > 0,
                            duration_ms=int((time.perf_counter() - sk_h_start) * 1000),
                        )
                if new_sources:
                    raise_if_cancelled(cancel_event)
                    sk_c_start = time.perf_counter()
                    sk_batch = await extract_claims_batch(
                        run_router,
                        topic,
                        new_sources,
                        plan.target_clusters,
                        concurrency=2,
                        max_claims_per_source=3,
                    )
                    raise_if_cancelled(cancel_event)
                    new_claims = sk_batch.claims
                    # Re-index newly added claims cleanly
                    start_cid = len(claims) + 1
                    for offset, nc in enumerate(new_claims):
                        nc.claim_id = f"C{start_cid + offset}"
                    claims.extend(new_claims)
                    sk_err_note = f" ({len(sk_batch.errors)} failed)" if sk_batch.errors else ""
                    await record_step(
                        stage="skeptic",
                        action="Extract counter-evidence claims",
                        input_summary=f"{len(new_sources)} new skeptical sources",
                        output_summary=f"+{len(new_claims)} counter-claims added to evidence pool{sk_err_note}",
                        provider=", ".join(sk_batch.providers_used),
                        duration_ms=int((time.perf_counter() - sk_c_start) * 1000),
                        metadata={"errors": [{"source_id": sid, "error": msg} for sid, msg in sk_batch.errors]},
                    )

        # ======================================================================
        # STAGE 5: Signed Evidence Graph & Contradiction Arbitration
        # ======================================================================
        raise_if_cancelled(cancel_event)
        await self._emit(
            on_progress,
            ProgressEvent(
                run_id=run_id,
                event_type="stage_start",
                stage="graph",
                message="Building Signed Evidence Graph & detecting contradictions...",
                counters=_progress_counters(),
            ),
        )
        g_start = time.perf_counter()
        graph: EvidenceGraph
        graph, g_resp = await build_evidence_graph(run_router, topic, claims, sources)
        raise_if_cancelled(cancel_event)
        await _emit_conflicts_snapshot(graph.conflicts, updated=False)
        await record_step(
            stage="graph",
            action="Build Evidence Graph & detect conflicts",
            input_summary=f"{len(claims)} claims across {len(sources)} sources",
            output_summary=f"{len(graph.edges)} edges, {len(graph.conflicts)} source disagreements detected",
            provider=f"{g_resp.provider}:{g_resp.model}" if g_resp else "",
            duration_ms=int((time.perf_counter() - g_start) * 1000),
        )

        # ======================================================================
        # STAGE 6: Targeted Tie-Breaker Search for Unresolved Conflicts
        # ======================================================================
        raise_if_cancelled(cancel_event)
        unresolved_with_query = [c for c in graph.conflicts if not c.resolved and c.tie_breaker_query]
        max_tie_breakers = 1 if depth == "quick" else 2
        remaining_slots = max(0, max_sources - len(sources))
        if unresolved_with_query and remaining_slots > 0:
            tb_specs: list[_ScheduledSearch] = []
            for target_conflict in unresolved_with_query[:max_tie_breakers]:
                raise_if_cancelled(cancel_event)
                tb_query = target_conflict.tie_breaker_query or target_conflict.topic
                tb_providers = [primary_web]
                if (
                    target_conflict.conflict_type in {ConflictType.METHODOLOGY_DIFF, ConflictType.SOURCE_QUALITY_GAP}
                    and "arxiv" in self.retrieval.connectors
                ):
                    tb_providers.append("arxiv")
                elif "wikipedia" in self.retrieval.connectors:
                    tb_providers.append("wikipedia")

                for prov in tb_providers:
                    tb_specs.append(
                        _ScheduledSearch(
                            provider=prov,
                            query=tb_query,
                            max_results=2,
                            label=target_conflict.conflict_id,
                        )
                    )

            async def _on_tie_breaker_result(
                _idx: int, spec: _ScheduledSearch, tb_ex: SearchExecutionResult
            ) -> None:
                nonlocal search_queries_total, search_cache_hits
                search_queries_total += 1
                if tb_ex.cache_hit:
                    search_cache_hits += 1
                await record_step(
                    stage="graph",
                    action=f"Tie-breaker search [{tb_ex.provider}]",
                    input_summary=spec.query,
                    output_summary=(
                        f"{len(tb_ex.results)} tie-breaker hits for {spec.label}"
                        + (f" (err: {tb_ex.error})" if tb_ex.error else "")
                    ),
                    provider=tb_ex.provider,
                    cache_hit=tb_ex.cache_hit,
                    duration_ms=tb_ex.duration_ms,
                )

            tb_execs = await self._execute_streaming_searches(
                tb_specs,
                use_cache=use_cache,
                cancel_event=controller,
                on_result=_on_tie_breaker_result,
            )
            tb_groups: list[list[SearchResult]] = [tb_ex.results for tb_ex in tb_execs]

            raise_if_cancelled(cancel_event)
            existing_urls = {canonicalize_url(s.url) for s in sources}
            tb_h_start = time.perf_counter()
            tb_sources, tb_p_hits = await self.retrieval.hydrate_sources(
                rank_search_hits(tb_groups),
                max_sources=min(3, remaining_slots),
                use_cache=use_cache,
                existing_urls=existing_urls,
                start_index=len(sources) + 1,
            )
            raise_if_cancelled(cancel_event)
            page_cache_hits += tb_p_hits
            if tb_sources:
                sources.extend(tb_sources)
                await record_step(
                    stage="graph",
                    action="Fetch tie-breaker sources",
                    input_summary=f"{sum(len(g) for g in tb_groups)} tie-breaker hits",
                    output_summary=f"+{len(tb_sources)} tie-breaker sources ({tb_p_hits} from page cache)",
                    cache_hit=tb_p_hits > 0,
                    duration_ms=int((time.perf_counter() - tb_h_start) * 1000),
                )
                tb_c_start = time.perf_counter()
                tb_batch = await extract_claims_batch(
                    run_router, topic, tb_sources, plan.target_clusters, concurrency=2, max_claims_per_source=2
                )
                raise_if_cancelled(cancel_event)
                tb_claims = tb_batch.claims
                start_cid = len(claims) + 1
                for offset, tc in enumerate(tb_claims):
                    tc.claim_id = f"C{start_cid + offset}"
                claims.extend(tb_claims)
                tb_err_note = f" ({len(tb_batch.errors)} failed)" if tb_batch.errors else ""
                await record_step(
                    stage="graph",
                    action="Extract tie-breaker claims",
                    input_summary=f"{len(tb_sources)} tie-breaker sources",
                    output_summary=f"+{len(tb_claims)} tie-breaker claims added{tb_err_note}",
                    provider=", ".join(tb_batch.providers_used),
                    duration_ms=int((time.perf_counter() - tb_c_start) * 1000),
                    metadata={"errors": [{"source_id": sid, "error": msg} for sid, msg in tb_batch.errors]},
                )

                if tb_claims:
                    raise_if_cancelled(cancel_event)
                    # Re-run graph arbitration explicitly passing prior conflicts for resolution
                    g2_start = time.perf_counter()
                    prior_conflicts = list(graph.conflicts)
                    graph, g2_resp = await build_evidence_graph(
                        run_router, topic, claims, sources, prior_conflicts=prior_conflicts
                    )
                    raise_if_cancelled(cancel_event)
                    await _emit_conflicts_snapshot(graph.conflicts, updated=True)
                    resolved_now = sum(1 for c in graph.conflicts if c.resolved)
                    await record_step(
                        stage="graph",
                        action="Re-arbitrate Evidence Graph with tie-breakers",
                        input_summary=f"{len(claims)} claims, {len(prior_conflicts)} prior conflicts",
                        output_summary=f"{len(graph.edges)} edges, {len(graph.conflicts)} conflicts ({resolved_now} resolved)",
                        provider=f"{g2_resp.provider}:{g2_resp.model}" if g2_resp else "",
                        duration_ms=int((time.perf_counter() - g2_start) * 1000),
                    )

        # ======================================================================
        # STAGE 7: Grounded Report Synthesis & SQLite Persistence
        # ======================================================================
        raise_if_cancelled(cancel_event)
        await self._emit(
            on_progress,
            ProgressEvent(
                run_id=run_id,
                event_type="stage_start",
                stage="synthesize",
                message="Compiling grounded report with section-level sources...",
                counters=_progress_counters(),
            ),
        )
        if not graph.claims:
            raise RuntimeError("Insufficient evidence: no claims could be extracted from retrieved sources.")
        w_start = time.perf_counter()
        summary, sections, overall_consensus, w_resp, removed_citations = await synthesize_report_sections(
            run_router, topic, sources, graph
        )
        raise_if_cancelled(cancel_event)
        removed_note = (
            f"; removed {len(removed_citations)} citation(s) to sources that do not exist"
            if removed_citations
            else ""
        )
        await record_step(
            stage="synthesize",
            action="Compile grounded report",
            input_summary=f"{len(graph.claims)} claims, {len(graph.conflicts)} conflicts",
            output_summary=(
                f"{len(sections)} sections compiled (consensus={int(overall_consensus * 100)}%){removed_note}"
            ),
            provider=f"{w_resp.provider}:{w_resp.model}",
            duration_ms=int((time.perf_counter() - w_start) * 1000),
            metadata={"removed_invalid_citations": sorted(set(removed_citations))},
        )

        metrics = RunMetrics(
            total_duration_ms=int((time.perf_counter() - t0) * 1000),
            llm_calls=run_router.call_count,
            total_input_tokens=run_router.total_input_tokens,
            total_output_tokens=run_router.total_output_tokens,
            search_queries_total=search_queries_total,
            search_cache_hits=search_cache_hits,
            page_cache_hits=page_cache_hits,
            sources_collected=len(sources),
            claims_extracted=len(graph.claims),
            claims_quote_verified=sum(1 for c in graph.claims if c.quote_verified),
            conflicts_detected=len(graph.conflicts),
            providers_used=sorted(run_router.providers_used),
        )

        report = ResearchReport(
            run_id=run_id,
            topic=topic,
            depth=depth,
            executive_summary=summary,
            overall_consensus=overall_consensus,
            sections=sections,
            sources=sources,
            evidence_graph=graph,
            steps=steps,
            metrics=metrics,
        )
        report.markdown = render_report_markdown(report)
        raise_if_cancelled(controller)

        save_fn = self.trace_store.save_report
        supports_commit_gate = "commit_gate" in inspect.signature(save_fn).parameters

        def _save_report_tx() -> bool:
            if controller.is_cancelled:
                return False
            if supports_commit_gate:
                return bool(save_fn(report, commit_gate=controller.commit_transaction))
            return controller.commit_transaction(lambda: save_fn(report))

        save_future = asyncio.ensure_future(asyncio.to_thread(_save_report_tx))
        save_future.add_done_callback(lambda fut: fut.exception() if not fut.cancelled() else None)
        try:
            saved = await asyncio.shield(save_future)
        except asyncio.CancelledError:
            if await controller.request_cancel_async():
                raise
            # Commit won atomically before cancellation reached the gate; absorb repeated cancels
            # until the already-committed save_future returns its definitive result.
            while not save_future.done():
                try:
                    await asyncio.shield(save_future)
                except asyncio.CancelledError:
                    continue
            saved = save_future.result()

        if not saved:
            raise asyncio.CancelledError("Research run cancelled before saving report.")

        try:
            await self._emit(
                on_progress,
                ProgressEvent(
                    run_id=run_id,
                    event_type="run_complete",
                    stage="complete",
                    message=f"Research complete ({report.run_id})",
                    payload={"run_id": report.run_id, "overall_consensus": report.overall_consensus},
                    counters=_progress_counters(),
                ),
            )
        except asyncio.CancelledError:
            if not controller.is_committed:
                raise
        return report
