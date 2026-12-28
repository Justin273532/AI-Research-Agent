"""Offline regression tests for typed progress counters and authoritative conflict snapshots (M2-11)."""

from __future__ import annotations

import json
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from evidentia.api import server
from evidentia.config import Settings
from evidentia.engine.pipeline import ResearchPipeline
from evidentia.llm.base import BaseLLMProvider, LLMResponse
from evidentia.llm.router import LLMRouter
from evidentia.models.events import ProgressCounters, ProgressEvent
from evidentia.models.schemas import SearchResult
from evidentia.retrieval.base import BaseSearchConnector
from evidentia.retrieval.manager import RetrievalManager
from evidentia.storage.cache import ResearchCache
from evidentia.storage.database import Database
from evidentia.storage.trace_store import TraceStore


def _source_text(tag: str, metric: str) -> str:
    return (
        f"Peer-reviewed benchmark {tag} recorded {metric} Wh/kg in 2026 solid-state automotive "
        f"cell prototypes under standard thermal cycling tests. "
    ) * 4


class _ProgressScriptedLLM(BaseLLMProvider):
    name = "progress-mock"
    model = "v1"

    def __init__(self, *, revised_conflicts_mode: str = "prune_one") -> None:
        # revised_conflicts_mode: "prune_one" ([K1, K2] -> [K1 resolved]) | "clear_all" ([K1, K2] -> [])
        self.revised_conflicts_mode = revised_conflicts_mode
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
                "target_clusters": ["Density", "Scale"],
                "queries": [
                    {"query": "initial query", "angle": "core", "connectors": ["web"]},
                ],
            }
        elif "verbatim_quote" in system_prompt:
            if "410 Wh/kg" in user_prompt:
                tag, metric = "s2-a", "410"
            elif "420 Wh/kg" in user_prompt:
                tag, metric = "s2-b", "420"
            elif "430 Wh/kg" in user_prompt:
                tag, metric = "s4-sk", "430"
            else:
                tag, metric = "s6-tb", "440"
            quote = (
                f"Peer-reviewed benchmark {tag} recorded {metric} Wh/kg in 2026 solid-state automotive "
                f"cell prototypes under standard thermal cycling tests."
            )
            payload = {
                "claims": [
                    {
                        "statement": f"Benchmark {tag} recorded {metric} Wh/kg in 2026 tests.",
                        "verbatim_quote": quote,
                        "topic_cluster": "Density",
                        "confidence": 0.9,
                    }
                ]
            }
        elif "vulnerabilities_noticed" in system_prompt:
            payload = {
                "vulnerabilities_noticed": "Need counter-evidence.",
                "counter_queries": [
                    {
                        "query": "skeptic query",
                        "hypothesis": "Independent labs may differ.",
                        "connectors": ["web"],
                    }
                ],
            }
        elif "edges" in system_prompt and "conflicts" in system_prompt:
            self.graph_calls += 1
            if self.graph_calls == 1:
                conflicts = [
                    {
                        "conflict_id": "K1",
                        "topic": "Cell energy density figure",
                        "conflict_type": "unresolved_debate",
                        "claim_a_ids": ["C1"],
                        "claim_b_ids": ["C2"],
                        "side_a_summary": "Lab A measured 410 Wh/kg.",
                        "side_b_summary": "Lab B measured 420 Wh/kg.",
                        "explanation": "Divergent prototype readings.",
                        "resolved": False,
                        "tie_breaker_query": "tiebreaker density check",
                    },
                    {
                        "conflict_id": "K2",
                        "topic": "Stale secondary discrepancy",
                        "conflict_type": "temporal_shift",
                        "claim_a_ids": ["C1"],
                        "claim_b_ids": ["C3"],
                        "side_a_summary": "Earlier reading.",
                        "side_b_summary": "Newer reading.",
                        "explanation": "Potential temporal shift.",
                        "resolved": False,
                        "tie_breaker_query": "tiebreaker scale check",
                    },
                ]
            elif self.revised_conflicts_mode == "clear_all":
                conflicts = []
            else:
                # Consolidate K1 (C1 vs C2) and K2 (C1 vs C3) into one resolved dossier K1 (C1 vs C2, C3),
                # legitimately pruning stale conflict ID K2 during Stage 6 re-arbitration!
                conflicts = [
                    {
                        "conflict_id": "K1",
                        "topic": "Cell energy density figure",
                        "conflict_type": "unresolved_debate",
                        "claim_a_ids": ["C1"],
                        "claim_b_ids": ["C2", "C3"],
                        "side_a_summary": "Lab A measured 410 Wh/kg.",
                        "side_b_summary": "Labs B and C measured 420–430 Wh/kg.",
                        "explanation": "Resolved by tie-breaker benchmark.",
                        "resolved": True,
                        "tie_breaker_query": None,
                    }
                ]
            payload = {"edges": [], "conflicts": conflicts}
        else:
            payload = {
                "executive_summary": "Verified findings [S1].",
                "sections": [
                    {
                        "heading": "Summary",
                        "content_markdown": "Verified solid-state findings [S1].",
                        "source_ids": ["S1"],
                        "claim_ids": ["C1"],
                    }
                ],
            }
        return LLMResponse(text=json.dumps(payload), provider=self.name, model=self.model)


class _ScriptedWeb(BaseSearchConnector):
    name = "duckduckgo"

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        if query == "initial query":
            return [
                SearchResult(
                    title="Init A",
                    url="https://init-a.example.org/doc",
                    snippet="Init A.",
                    provider=self.name,
                    raw_content=_source_text("s2-a", "410"),
                ),
                SearchResult(
                    title="Init B",
                    url="https://init-b.example.org/doc",
                    snippet="Init B.",
                    provider=self.name,
                    raw_content=_source_text("s2-b", "420"),
                ),
            ]
        if query == "skeptic query":
            return [
                SearchResult(
                    title="Skeptic Source",
                    url="https://skeptic.example.org/doc",
                    snippet="Skeptic.",
                    provider=self.name,
                    raw_content=_source_text("s4-sk", "430"),
                )
            ]
        return [
            SearchResult(
                title="Tie-Breaker Source",
                url="https://tiebreaker.example.org/doc",
                snippet="Tie-breaker.",
                provider=self.name,
                raw_content=_source_text("s6-tb", "440"),
            )
        ]


async def test_pipeline_emits_extract_stage_and_cumulative_counters_matching_final_report(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "typed_progress.db")
    settings = Settings(
        _env_file=None,
        evidentia_db_path=str(tmp_path / "typed_progress.db"),
        evidentia_max_sources=10,
    )
    events: list[ProgressEvent] = []

    llm = _ProgressScriptedLLM(revised_conflicts_mode="prune_one")
    router = LLMRouter(fast_providers=[llm], deep_providers=[llm], min_interval_seconds=0.0, retry_base_delay=0.0)
    pipeline = ResearchPipeline(
        settings=settings,
        router=router,
        retrieval=RetrievalManager(cache=ResearchCache(db), connectors={"duckduckgo": _ScriptedWeb()}),
        trace_store=TraceStore(db),
    )

    report = await pipeline.run(
        "Solid-state battery progress",
        depth="standard",
        use_cache=False,
        enable_skeptic=True,
        on_progress=events.append,
    )

    # 1. Explicit reading stage (`extract`) is emitted in exact stage progression
    stage_starts = [ev.stage for ev in events if ev.event_type == "stage_start"]
    assert stage_starts == ["planner", "search", "extract", "claims", "skeptic", "graph", "synthesize"]

    # 2. Every pipeline event carries typed ProgressCounters; monotonic without double-counting
    assert all(ev.counters is not None for ev in events)
    prev_searches = prev_sources = prev_claims = 0
    for ev in events:
        assert ev.counters is not None
        assert ev.counters.searches >= prev_searches
        assert ev.counters.sources >= prev_sources
        assert ev.counters.claims >= prev_claims
        prev_searches = ev.counters.searches
        prev_sources = ev.counters.sources
        prev_claims = ev.counters.claims

    # Verify progressive increments across Stage 2 (2 sources), Stage 4 (+1=3), Stage 6 (+1=4)
    source_progression = sorted({ev.counters.sources for ev in events if ev.counters is not None})
    assert source_progression == [0, 2, 3, 4]
    claim_progression = sorted({ev.counters.claims for ev in events if ev.counters is not None})
    assert claim_progression == [0, 2, 3, 4]

    # 3. Final run_complete counters match report.metrics 1:1
    final_ev = events[-1]
    assert final_ev.event_type == "run_complete"
    assert final_ev.counters == ProgressCounters(
        searches=report.metrics.search_queries_total,
        sources=report.metrics.sources_collected,
        claims=report.metrics.claims_extracted,
        conflicts=report.metrics.conflicts_detected,
    )

    # 4. Authoritative conflict snapshots: Stage 5 had [K1, K2]; Stage 6 pruned K2 leaving [K1]
    snapshots = [ev for ev in events if ev.event_type == "conflicts_updated"]
    assert len(snapshots) == 2
    assert [c["conflict_id"] for c in snapshots[0].payload["conflicts"]] == ["K1", "K2"]
    assert snapshots[0].counters is not None and snapshots[0].counters.conflicts == 2
    assert [c["conflict_id"] for c in snapshots[1].payload["conflicts"]] == ["K1"]
    assert snapshots[1].payload["conflicts"][0]["resolved"] is True
    assert snapshots[1].counters is not None and snapshots[1].counters.conflicts == 1


async def test_stage6_re_arbitration_zero_conflicts_emits_empty_authoritative_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evidentia.engine import pipeline as pipeline_mod
    from evidentia.models.schemas import EvidenceGraph

    db = Database(tmp_path / "zero_conflicts.db")
    settings = Settings(
        _env_file=None,
        evidentia_db_path=str(tmp_path / "zero_conflicts.db"),
        evidentia_max_sources=10,
    )
    events: list[ProgressEvent] = []

    orig_build_graph = pipeline_mod.build_evidence_graph
    calls = {"n": 0}

    async def _re_arbitrate_to_empty(router, topic, claims, sources, prior_conflicts=None):
        calls["n"] += 1
        graph, resp = await orig_build_graph(
            router, topic, claims, sources, prior_conflicts=prior_conflicts
        )
        if calls["n"] >= 2:
            # Simulate revised Stage 6 graph returning zero conflicts after re-arbitration
            return EvidenceGraph(claims=graph.claims, edges=graph.edges, conflicts=[]), resp
        return graph, resp

    monkeypatch.setattr(pipeline_mod, "build_evidence_graph", _re_arbitrate_to_empty)

    llm = _ProgressScriptedLLM(revised_conflicts_mode="clear_all")
    router = LLMRouter(fast_providers=[llm], deep_providers=[llm], min_interval_seconds=0.0, retry_base_delay=0.0)
    pipeline = ResearchPipeline(
        settings=settings,
        router=router,
        retrieval=RetrievalManager(cache=ResearchCache(db), connectors={"duckduckgo": _ScriptedWeb()}),
        trace_store=TraceStore(db),
    )

    report = await pipeline.run(
        "Solid-state battery progress",
        depth="standard",
        use_cache=False,
        enable_skeptic=True,
        on_progress=events.append,
    )

    snapshots = [ev for ev in events if ev.event_type == "conflicts_updated"]
    assert len(snapshots) == 2
    assert [c["conflict_id"] for c in snapshots[0].payload["conflicts"]] == ["K1", "K2"]
    # Second snapshot MUST still be emitted with empty [] so UI clears stale conflicts!
    assert snapshots[1].payload["conflicts"] == []
    assert snapshots[1].counters is not None and snapshots[1].counters.conflicts == 0
    assert report.metrics.conflicts_detected == 0
    assert events[-1].counters is not None and events[-1].counters.conflicts == 0


async def test_re_arbitration_replacing_conflict_ids_emits_snapshot_before_individual_events_and_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replacing [K1, K2] with [K3] must emit conflicts_updated([K3]) BEFORE conflict_found(K3) and record_step."""
    from evidentia.engine import pipeline as pipeline_mod
    from evidentia.models.schemas import ConflictDossier, ConflictType, EvidenceGraph

    db = Database(tmp_path / "replace_k3.db")
    settings = Settings(
        _env_file=None,
        evidentia_db_path=str(tmp_path / "replace_k3.db"),
        evidentia_max_sources=10,
    )
    events: list[ProgressEvent] = []

    orig_build_graph = pipeline_mod.build_evidence_graph
    calls = {"n": 0}

    async def _re_arbitrate_to_k3(router, topic, claims, sources, prior_conflicts=None):
        calls["n"] += 1
        graph, resp = await orig_build_graph(
            router, topic, claims, sources, prior_conflicts=prior_conflicts
        )
        if calls["n"] >= 2:
            replacement = ConflictDossier(
                conflict_id="K3",
                topic="Consolidated energy density finding",
                claim_a_ids=["C1"],
                claim_b_ids=["C2", "C3"],
                side_a_summary="Lab A measured 410 Wh/kg.",
                side_b_summary="Labs B and C measured 420–430 Wh/kg.",
                conflict_type=ConflictType.UNRESOLVED_DEBATE,
                explanation="Consolidated after tie-breaker.",
                resolved=True,
            )
            return EvidenceGraph(claims=graph.claims, edges=graph.edges, conflicts=[replacement]), resp
        return graph, resp

    monkeypatch.setattr(pipeline_mod, "build_evidence_graph", _re_arbitrate_to_k3)

    llm = _ProgressScriptedLLM(revised_conflicts_mode="prune_one")
    router = LLMRouter(fast_providers=[llm], deep_providers=[llm], min_interval_seconds=0.0, retry_base_delay=0.0)
    pipeline = ResearchPipeline(
        settings=settings,
        router=router,
        retrieval=RetrievalManager(cache=ResearchCache(db), connectors={"duckduckgo": _ScriptedWeb()}),
        trace_store=TraceStore(db),
    )

    await pipeline.run(
        "Solid-state battery progress",
        depth="standard",
        use_cache=False,
        enable_skeptic=True,
        on_progress=events.append,
    )

    # Simulate live client reduction frame by frame: conflict list length MUST equal counters.conflicts on every event!
    live_conflicts: list[str] = []
    seen_re_arb_snapshot = False
    for ev in events:
        if ev.event_type == "conflicts_updated":
            live_conflicts = [c["conflict_id"] for c in ev.payload["conflicts"]]
            if live_conflicts == ["K3"]:
                seen_re_arb_snapshot = True
        elif ev.event_type == "conflict_found":
            cid = ev.payload["conflict_id"]
            if cid not in live_conflicts:
                live_conflicts.append(cid)
        assert ev.counters is not None
        assert len(live_conflicts) == ev.counters.conflicts, (
            f"Mismatch on {ev.event_type} ({ev.stage}): list={live_conflicts} vs counter={ev.counters.conflicts}"
        )
        # Never show 3 transient conflicts [K1, K2, K3]
        assert len(live_conflicts) <= 2

    assert seen_re_arb_snapshot is True
    # Confirm ordering: conflicts_updated([K3]) came strictly BEFORE conflict_found(K3) and Re-arbitrate step
    idx_snap = next(
        i for i, e in enumerate(events)
        if e.event_type == "conflicts_updated" and [c["conflict_id"] for c in e.payload["conflicts"]] == ["K3"]
    )
    idx_found = next(
        i for i, e in enumerate(events)
        if e.event_type == "conflict_found" and e.payload.get("conflict_id") == "K3"
    )
    idx_step = next(
        i for i, e in enumerate(events)
        if e.event_type == "step_logged" and e.step is not None and e.step.action.startswith("Re-arbitrate")
    )
    assert idx_snap < idx_found < idx_step


def test_sse_stream_serializes_typed_counters_and_conflicts_updated_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server._write_timestamps.clear()
    monkeypatch.setenv("EVIDENTIA_DB_PATH", str(tmp_path / "sse_typed.db"))
    client = TestClient(server.app, base_url="http://127.0.0.1:8000")

    live = server.LiveRun("run_typed01", "Typed progress")
    live.push(
        ProgressEvent(
            run_id="run_typed01",
            event_type="stage_start",
            stage="extract",
            message="Reading pages...",
            counters=ProgressCounters(searches=3, sources=0, claims=0, conflicts=0),
        )
    )
    live.push(
        ProgressEvent(
            run_id="run_typed01",
            event_type="conflicts_updated",
            stage="graph",
            message="No unresolved source disagreements",
            payload={"conflicts": []},
            counters=ProgressCounters(searches=5, sources=4, claims=6, conflicts=0),
        )
    )
    live.finish("completed")
    server._live_runs["run_typed01"] = live
    try:
        body = client.get("/api/research/run_typed01/stream").text
        assert "event: stage_start" in body
        assert "event: conflicts_updated" in body
        assert '"searches": 5, "sources": 4, "claims": 6, "conflicts": 0' in body
        assert '"conflicts": []' in body
    finally:
        server._live_runs.pop("run_typed01", None)
