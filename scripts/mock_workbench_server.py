#!/usr/bin/env python3
"""Offline loopback-only mocked Evidentia workbench server for browser regression testing.

This launcher runs the real FastAPI app and packaged static bundle (`src/evidentia/api/static/`)
against an isolated temporary SQLite database while:
  1. Never reading `.env` and clearing all provider API key environment variables.
  2. Blocking all non-loopback DNS lookups and socket connections (zero live AI/web calls).
  3. Replacing `ResearchPipeline.from_settings` with deterministic scripted offline runs
     for SSE reconnect, conflict snapshot replacement, and cooperative cancellation flows.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import ipaddress
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
from typing import Any, Awaitable, Callable

# Ensure local `src/` is importable when invoked as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from evidentia.cancellation import current_cancel_controller  # noqa: E402
from evidentia.config import Settings  # noqa: E402
from evidentia.engine.synthesizer import render_report_markdown  # noqa: E402
from evidentia.models.events import ProgressCounters, ProgressEvent  # noqa: E402
from evidentia.models.schemas import (  # noqa: E402
    AtomicClaim,
    AuthorityTier,
    ConflictDossier,
    ConflictType,
    EdgeRelation,
    EvidenceEdge,
    EvidenceGraph,
    ReportSection,
    ResearchReport,
    ResearchStep,
    RunMetrics,
    SourceDocument,
)
from evidentia.storage.database import Database  # noqa: E402
from evidentia.storage.trace_store import TraceStore  # noqa: E402

_PROVIDER_ENV_KEYS = (
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "TAVILY_API_KEY",
    "OLLAMA_BASE_URL",
)

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def is_loopback_host(host: Any) -> bool:
    """Return True only for explicit local loopback addresses."""
    if not isinstance(host, str):
        return False
    cleaned = host.strip().lower().strip("[]")
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    if cleaned in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def install_loopback_only_network_guard() -> Callable[[], None]:
    """Block all external DNS and socket connections while allowing local loopback only.

    Returns a restore callback for unit tests.
    """
    original_getaddrinfo = socket.getaddrinfo
    original_gethostbyname = socket.gethostbyname
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def guarded_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        if host is None or is_loopback_host(host):
            return original_getaddrinfo(host, port, family, type, proto, flags)
        raise RuntimeError(f"Offline browser gate blocked non-loopback DNS lookup: {host!r}")

    def guarded_gethostbyname(hostname):
        if is_loopback_host(hostname):
            return original_gethostbyname(hostname)
        raise RuntimeError(f"Offline browser gate blocked non-loopback gethostbyname: {hostname!r}")

    def _assert_loopback_addr(sock: socket.socket, address: Any) -> None:
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return
        host = address[0] if isinstance(address, tuple) and address else None
        if not is_loopback_host(host):
            raise RuntimeError(f"Offline browser gate blocked non-loopback socket connect: {address!r}")

    def guarded_connect(self, address):
        _assert_loopback_addr(self, address)
        return original_connect(self, address)

    def guarded_connect_ex(self, address):
        _assert_loopback_addr(self, address)
        return original_connect_ex(self, address)

    socket.getaddrinfo = guarded_getaddrinfo  # type: ignore[assignment]
    socket.gethostbyname = guarded_gethostbyname  # type: ignore[assignment]
    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]

    def restore() -> None:
        socket.getaddrinfo = original_getaddrinfo  # type: ignore[assignment]
        socket.gethostbyname = original_gethostbyname  # type: ignore[assignment]
        socket.socket.connect = original_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = original_connect_ex  # type: ignore[method-assign]

    return restore


class OfflineMockSettings(Settings):
    """Settings subclass that never reads `.env` and reports an offline mock provider."""

    def configured_llm_providers(self) -> list[str]:
        return ["mock-offline"]


def build_wide_gate_report() -> ResearchReport:
    """Build deterministic fixture exercising wide tables, code, long conflicts, links, and receipts."""
    long_identifier = (
        "benchmark_identifier_without_any_spaces_"
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    )
    long_verdict_token = (
        "resolution_verdict_unbroken_token_"
        "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
    )

    sources = [
        SourceDocument(
            source_id="S1",
            url="https://example.org/studies/wide-battery-bench",
            title="Offline Battery Benchmark Study & Thermal Protocol",
            domain="example.org",
            provider="arxiv",
            authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
            published_date="2026-04-10",
            date_provenance="published",
            excerpt="Controlled laboratory cells reached 412 Wh/kg across 800 cycles.",
            full_text=(
                "In controlled offline benchmark simulations, prototype sulfide solid-state cells "
                "reached 412 Wh/kg across 800 charge cycles at 25 C. "
                "Thermal runaway onset shifted upward by 115 C compared with baseline liquid packs."
            ),
            from_cache=False,
            word_count=34,
        ),
        SourceDocument(
            source_id="S2",
            url="javascript:alert('unsafe-source-url')",
            title="Untrusted Scheme Field Note",
            domain="example.net",
            provider="duckduckgo",
            authority_tier=AuthorityTier.GENERAL_WEB,
            published_date="2026-05-02",
            date_provenance="modified",
            excerpt="Field trials reported 320 Wh/kg pack density under ambient winter conditions.",
            full_text="",
            content_kind="search_snippet",
            excerpt_kind="search_snippet",
            from_cache=False,
            word_count=11,
        ),
    ]

    claims = [
        AtomicClaim(
            claim_id="C1",
            source_id="S1",
            statement="Controlled benchmark cells achieved 412 Wh/kg across 800 cycles.",
            verbatim_quote="prototype sulfide solid-state cells reached 412 Wh/kg across 800 charge cycles at 25 C.",
            quote_verified=True,
            receipt_source="full_text",
            published_date="2026-04-10",
            date_provenance="published",
            topic_cluster="Energy Density",
            authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
            confidence=0.94,
        ),
        AtomicClaim(
            claim_id="C2",
            source_id="S1",
            statement="Thermal runaway onset increased by 115 C relative to liquid baseline cells.",
            verbatim_quote="Thermal runaway onset shifted upward by 115 C compared with baseline liquid packs.",
            quote_verified=True,
            receipt_source="full_text",
            published_date="2026-04-10",
            date_provenance="published",
            topic_cluster="Thermal Safety",
            authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
            confidence=0.91,
        ),
        AtomicClaim(
            claim_id="C3",
            source_id="S2",
            statement="Winter field trials measured 320 Wh/kg pack density in ambient operation.",
            verbatim_quote="Field trials reported 320 Wh/kg pack density under ambient winter conditions.",
            quote_verified=True,
            receipt_source="excerpt",
            published_date="2026-05-02",
            date_provenance="modified",
            topic_cluster="Energy Density",
            authority_tier=AuthorityTier.GENERAL_WEB,
            confidence=0.72,
        ),
    ]

    edges = [
        EvidenceEdge(
            edge_id="E1",
            source_claim_id="C2",
            target_claim_id="C1",
            relation=EdgeRelation.SUPPORTS,
            rationale="Higher thermal onset supports the safety profile of the same prototype chemistry.",
        ),
        EvidenceEdge(
            edge_id="E2",
            source_claim_id="C3",
            target_claim_id="C1",
            relation=EdgeRelation.CONTRADICTS,
            rationale="Pack-level winter field measurements are lower than cell-level 25 C lab results.",
        ),
    ]

    conflicts = [
        ConflictDossier(
            conflict_id="K1",
            topic="Cell-level 412 Wh/kg vs pack-level 320 Wh/kg measurements",
            claim_a_ids=["C1"],
            claim_b_ids=["C3"],
            side_a_summary="Lab cells reached 412 Wh/kg at 25 C.",
            side_b_summary="Field packs measured 320 Wh/kg in winter.",
            conflict_type=ConflictType.METHODOLOGY_DIFF,
            explanation=f"Protocol divergence traced to {long_identifier} across test rigs.",
            resolution_verdict=f"Separate cell and pack baselines under {long_verdict_token} before comparing.",
            resolved=True,
        )
    ]

    graph = EvidenceGraph(
        claims=claims,
        edges=edges,
        conflicts=conflicts,
        clusters=["Energy Density", "Thermal Safety"],
    )

    wide_table = (
        "| ArchitectureVariant | CellEnergyDensityWhKg | PackEnergyDensityWhKg | CycleLifeAt25C | ThermalOnsetDeltaC | VerificationStatusLabel |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| SulfidePrototypeRevA | 412 Wh/kg | 320 Wh/kg | 800 cycles | +115 C | ConfirmedFullTextReceipt |\n"
        "| LiquidBaselineRevB | 285 Wh/kg | 220 Wh/kg | 1200 cycles | 0 C | ExcerptOnlyBaselineCheck |\n"
    )
    wide_code = (
        "```json\n"
        '{"protocol":"offline-release-gate","unbroken_payload":"'
        + "x" * 160
        + '","status":"verified"}\n'
        "```"
    )

    sections = [
        ReportSection(
            section_id="SEC1",
            heading="Wide Matrix, Code Containment, and Link Safety",
            content_markdown=(
                "Prototype cells achieved **412 Wh/kg** at 25 C [S1], whereas winter pack trials "
                "reported **320 Wh/kg** [S2]. Read the [Official Protocol](https://example.org/protocol) "
                "and ignore [Unsafe Link](javascript:alert(1)).\n\n"
                f"{wide_table}\n\n"
                f"{wide_code}"
            ),
            source_ids=["S1", "S2"],
            claim_ids=["C1", "C2", "C3"],
            consensus_score=0.78,
            contested=True,
        )
    ]

    report = ResearchReport(
        run_id="run_wide_gate_01",
        topic="Wide table, conflict wrapping, and link safety benchmark",
        depth="standard",
        created_at="2026-06-21T10:00:00+00:00",
        executive_summary=(
            "Controlled cells reached **412 Wh/kg** [S1], while winter pack trials measured **320 Wh/kg** [S2]. "
            "See [Official Protocol](https://example.org/protocol) for methodology details."
        ),
        sections=sections,
        sources=sources,
        evidence_graph=graph,
        steps=[
            ResearchStep(
                step_index=1,
                stage="planner",
                action="Plan offline fixture queries",
                output_summary="Prepared 2 benchmark queries",
                duration_ms=12,
            ),
            ResearchStep(
                step_index=2,
                stage="synthesize",
                action="Assemble report",
                output_summary="Rendered cited report with 2 sources",
                duration_ms=18,
            ),
        ],
        metrics=RunMetrics(
            total_duration_ms=30,
            llm_calls=0,
            search_queries_total=2,
            sources_collected=2,
            claims_extracted=3,
            claims_quote_verified=3,
            conflicts_detected=1,
            providers_used=["mock-offline"],
        ),
    )
    report.markdown = render_report_markdown(report)
    return report


def build_secondary_gate_report() -> ResearchReport:
    """Build second deterministic report for Unicode history search and per-report state isolation."""
    sources = [
        SourceDocument(
            source_id="S1",
            url="https://example.org/energie-angstrom",
            title="ÉNERGIE Ångström Grid Storage Review",
            domain="example.org",
            provider="arxiv",
            authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
            published_date="2026-05-15",
            date_provenance="published",
            excerpt="Grid-scale LFP installations exceeded 180 GWh globally in 2025.",
            full_text=(
                "Grid-scale LFP battery installations exceeded 180 GWh globally in 2025, "
                "reducing peak curtailment across solar-heavy regional networks."
            ),
            from_cache=False,
            word_count=19,
        )
    ]
    claims = [
        AtomicClaim(
            claim_id="C1",
            source_id="S1",
            statement="Grid-scale LFP installations exceeded 180 GWh globally in 2025.",
            verbatim_quote="Grid-scale LFP battery installations exceeded 180 GWh globally in 2025,",
            quote_verified=True,
            receipt_source="full_text",
            published_date="2026-05-15",
            date_provenance="published",
            topic_cluster="Grid Deployment",
            authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
            confidence=0.93,
        ),
        AtomicClaim(
            claim_id="C2",
            source_id="S1",
            statement="LFP storage reduced peak curtailment across solar-heavy regional networks.",
            verbatim_quote="reducing peak curtailment across solar-heavy regional networks.",
            quote_verified=True,
            receipt_source="full_text",
            published_date="2026-05-15",
            date_provenance="published",
            topic_cluster="Grid Stability",
            authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
            confidence=0.89,
        ),
    ]
    edges = [
        EvidenceEdge(
            edge_id="E1",
            source_claim_id="C2",
            target_claim_id="C1",
            relation=EdgeRelation.SUPPORTS,
            rationale="Curtailment reduction accompanies global LFP capacity additions.",
        )
    ]
    report = ResearchReport(
        run_id="run_second_gate_02",
        topic="ÉNERGIE Ångström secondary storage benchmark",
        depth="quick",
        created_at="2026-06-22T11:30:00+00:00",
        executive_summary="Global grid-scale LFP installations exceeded 180 GWh in 2025 [S1].",
        sections=[
            ReportSection(
                section_id="SEC1",
                heading="Grid Deployment Overview",
                content_markdown=(
                    "Grid-scale LFP installations exceeded **180 GWh** in 2025 [S1], "
                    "reducing peak solar curtailment across regional grids [S1]."
                ),
                source_ids=["S1"],
                claim_ids=["C1", "C2"],
                consensus_score=0.91,
                contested=False,
            )
        ],
        sources=sources,
        evidence_graph=EvidenceGraph(
            claims=claims,
            edges=edges,
            conflicts=[],
            clusters=["Grid Deployment", "Grid Stability"],
        ),
        steps=[
            ResearchStep(
                step_index=1,
                stage="planner",
                action="Plan secondary query",
                output_summary="Prepared 1 query",
                duration_ms=8,
            )
        ],
        metrics=RunMetrics(
            total_duration_ms=16,
            llm_calls=0,
            search_queries_total=1,
            sources_collected=1,
            claims_extracted=2,
            claims_quote_verified=2,
            conflicts_detected=0,
            providers_used=["mock-offline"],
        ),
    )
    report.markdown = render_report_markdown(report)
    return report


def build_completed_live_report(run_id: str, topic: str, depth: str) -> ResearchReport:
    """Build deterministic report persisted when a mocked live SSE run finishes."""
    sources = [
        SourceDocument(
            source_id="S1",
            url="https://example.org/live-sse-study",
            title="Offline Mocked Live SSE Verification Report",
            domain="example.org",
            provider="arxiv",
            authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
            published_date="2026-06-15",
            date_provenance="published",
            excerpt="Monotonic SSE cursors prevent duplicate progress events after reconnect.",
            full_text=(
                "Monotonic SSE cursors prevent duplicate progress events after reconnect "
                "and preserve atomic disagreement snapshots across arbitration rounds."
            ),
            from_cache=False,
            word_count=19,
        )
    ]
    claims = [
        AtomicClaim(
            claim_id="C1",
            source_id="S1",
            statement="Monotonic SSE cursors prevent duplicate progress events after reconnect.",
            verbatim_quote="Monotonic SSE cursors prevent duplicate progress events after reconnect",
            quote_verified=True,
            receipt_source="full_text",
            published_date="2026-06-15",
            date_provenance="published",
            topic_cluster="Streaming Reliability",
            authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
            confidence=0.95,
        )
    ]
    report = ResearchReport(
        run_id=run_id,
        topic=topic,
        depth=depth,
        created_at=datetime.now(timezone.utc).isoformat(),
        executive_summary="Monotonic SSE cursors prevent duplicate events after reconnect [S1].",
        sections=[
            ReportSection(
                section_id="SEC1",
                heading="Resumable Stream Findings",
                content_markdown=(
                    "Resuming from a monotonic cursor avoids replaying previously confirmed "
                    "progress steps after a transient drop [S1]."
                ),
                source_ids=["S1"],
                claim_ids=["C1"],
                consensus_score=0.95,
                contested=False,
            )
        ],
        sources=sources,
        evidence_graph=EvidenceGraph(
            claims=claims,
            edges=[],
            conflicts=[],
            clusters=["Streaming Reliability"],
        ),
        steps=[
            ResearchStep(
                step_index=1,
                stage="planner",
                action="Plan offline queries",
                output_summary="Planned 2 queries",
                duration_ms=10,
            ),
            ResearchStep(
                step_index=2,
                stage="search",
                action="Run offline search",
                output_summary="Retrieved 2 candidate URLs",
                duration_ms=15,
            ),
            ResearchStep(
                step_index=3,
                stage="extract",
                action="Read candidate pages",
                output_summary="Read 2 pages",
                duration_ms=12,
            ),
        ],
        metrics=RunMetrics(
            total_duration_ms=37,
            llm_calls=0,
            search_queries_total=2,
            sources_collected=1,
            claims_extracted=1,
            claims_quote_verified=1,
            conflicts_detected=0,
            providers_used=["mock-offline"],
        ),
    )
    report.markdown = render_report_markdown(report)
    return report


class _GateController:
    """Synchronization hooks used exclusively by the offline browser regression runner."""

    def __init__(self) -> None:
        self.gates: dict[tuple[str, str], asyncio.Event] = {}
        self.health_hold_active: bool = False
        self.health_release_event: asyncio.Event | None = None
        self.health_in_flight: int = 0
        self.health_completed_since_hold: int = 0

    def get_gate(self, run_id: str, stage: str = "continue") -> asyncio.Event:
        key = (run_id, stage)
        gate = self.gates.get(key)
        if gate is None:
            gate = asyncio.Event()
            self.gates[key] = gate
        return gate

    def release(self, run_id: str, stage: str = "continue") -> None:
        self.get_gate(run_id, stage).set()

    def arm_health_hold(self) -> None:
        self.health_hold_active = True
        self.health_release_event = asyncio.Event()
        self.health_in_flight = 0
        self.health_completed_since_hold = 0

    def release_health_hold(self) -> None:
        self.health_hold_active = False
        if self.health_release_event is not None:
            self.health_release_event.set()

    def health_state(self) -> dict[str, Any]:
        return {
            "holding": self.health_hold_active,
            "in_flight": self.health_in_flight,
            "completed_since_hold": self.health_completed_since_hold,
        }


def validate_fresh_mock_db_path(db_path: Path) -> Path:
    """Fail closed if `db_path` is in-memory, a symlink, or already exists on disk."""
    raw = str(db_path).strip()
    if not raw or raw == ":memory:":
        raise ValueError("Mock workbench server requires a fresh file-backed temporary database path")
    candidate = Path(db_path)
    sidecars = (
        candidate,
        Path(f"{candidate}-wal"),
        Path(f"{candidate}-shm"),
        Path(f"{candidate}-journal"),
    )
    for path in sidecars:
        if path.is_symlink() or path.exists():
            raise FileExistsError(
                f"Refusing to seed mock fixtures into existing database path: {path}"
            )
    return candidate


class MockOfflinePipeline:
    """Deterministic scripted pipeline replacing real LLM/search calls for browser E2E."""

    def __init__(self, settings: Settings, controller: _GateController) -> None:
        self.settings = settings
        self.controller = controller
        self.store = TraceStore(Database.for_path(settings.db_path))

    async def run(
        self,
        topic: str,
        *,
        depth: str = "standard",
        use_cache: bool = True,
        enable_skeptic: bool | None = None,
        on_progress: Callable[[ProgressEvent], Awaitable[None]] | None = None,
        run_id: str | None = None,
    ) -> ResearchReport:
        del use_cache, enable_skeptic
        rid = run_id or "run_mock_offline"
        cancel_ctrl = current_cancel_controller()

        async def emit(ev: ProgressEvent) -> None:
            if cancel_ctrl is not None and cancel_ctrl.is_cancelled:
                raise asyncio.CancelledError()
            if on_progress is not None:
                await on_progress(ev)

        if "CANCEL_COOP_TEST" in topic:
            await emit(
                ProgressEvent(
                    run_id=rid,
                    event_type="stage_start",
                    stage="planner",
                    message="Planning offline cancellation check...",
                    counters=ProgressCounters(searches=0, sources=0, claims=0, conflicts=0),
                )
            )
            await emit(
                ProgressEvent(
                    run_id=rid,
                    event_type="step_logged",
                    stage="planner",
                    message="Planned 1 offline query",
                    step=ResearchStep(
                        step_index=1,
                        stage="planner",
                        action="Plan offline queries",
                        output_summary="Planned 1 offline query",
                        duration_ms=5,
                    ),
                    counters=ProgressCounters(searches=0, sources=0, claims=0, conflicts=0),
                )
            )
            await emit(
                ProgressEvent(
                    run_id=rid,
                    event_type="stage_start",
                    stage="search",
                    message="Waiting cooperatively for Stop button...",
                    counters=ProgressCounters(searches=1, sources=0, claims=0, conflicts=0),
                )
            )
            # Wait cooperatively until cancelled by POST /api/research/{run_id}/cancel
            while True:
                if cancel_ctrl is not None and cancel_ctrl.is_cancelled:
                    raise asyncio.CancelledError()
                await asyncio.sleep(0.05)

        # Default & SSE_RECONNECT_TEST scripted run
        await emit(
            ProgressEvent(
                run_id=rid,
                event_type="stage_start",
                stage="planner",
                message="Planning offline verification queries...",
                counters=ProgressCounters(searches=0, sources=0, claims=0, conflicts=0),
            )
        )
        await emit(
            ProgressEvent(
                run_id=rid,
                event_type="step_logged",
                stage="planner",
                message="Planned 2 queries",
                step=ResearchStep(
                    step_index=1,
                    stage="planner",
                    action="Plan offline queries",
                    output_summary="Planned 2 queries",
                    duration_ms=6,
                ),
                counters=ProgressCounters(searches=0, sources=0, claims=0, conflicts=0),
            )
        )
        await emit(
            ProgressEvent(
                run_id=rid,
                event_type="stage_start",
                stage="search",
                message="Searching offline fixtures...",
                counters=ProgressCounters(searches=0, sources=0, claims=0, conflicts=0),
            )
        )
        await emit(
            ProgressEvent(
                run_id=rid,
                event_type="step_logged",
                stage="search",
                message="Found 2 sources",
                step=ResearchStep(
                    step_index=2,
                    stage="search",
                    action="Run offline search",
                    output_summary="Found 2 sources",
                    duration_ms=10,
                ),
                counters=ProgressCounters(searches=2, sources=0, claims=0, conflicts=0),
            )
        )
        await emit(
            ProgressEvent(
                run_id=rid,
                event_type="conflicts_updated",
                stage="graph",
                message="Found 2 initial disagreements",
                counters=ProgressCounters(searches=2, sources=2, claims=3, conflicts=2),
                payload={
                    "conflicts": [
                        {
                            "conflict_id": "K1",
                            "topic": "Initial synthetic conflict K1",
                            "conflict_type": "methodology_diff",
                            "resolved": False,
                        },
                        {
                            "conflict_id": "K2",
                            "topic": "Initial synthetic conflict K2",
                            "conflict_type": "outdated_vs_current",
                            "resolved": False,
                        },
                    ],
                },
            )
        )

        if "SSE_RECONNECT_TEST" in topic:
            gate = self.controller.get_gate(rid)
            try:
                await asyncio.wait_for(gate.wait(), timeout=20.0)
            except asyncio.TimeoutError:
                pass

        await emit(
            ProgressEvent(
                run_id=rid,
                event_type="stage_start",
                stage="extract",
                message="Reading pages...",
                counters=ProgressCounters(searches=2, sources=2, claims=3, conflicts=2),
            )
        )
        await emit(
            ProgressEvent(
                run_id=rid,
                event_type="step_logged",
                stage="extract",
                message="Read 2 pages",
                step=ResearchStep(
                    step_index=3,
                    stage="extract",
                    action="Read pages",
                    output_summary="Read 2 pages",
                    duration_ms=8,
                ),
                counters=ProgressCounters(searches=2, sources=2, claims=3, conflicts=2),
            )
        )
        await emit(
            ProgressEvent(
                run_id=rid,
                event_type="conflicts_updated",
                stage="arbitrator",
                message="Re-arbitrated disagreements atomically",
                counters=ProgressCounters(searches=2, sources=2, claims=3, conflicts=1),
                payload={
                    "conflicts": [
                        {
                            "conflict_id": "K3",
                            "topic": "Final reconciled disagreement K3",
                            "conflict_type": "scope_mismatch",
                            "resolved": True,
                        }
                    ],
                },
            )
        )
        if "SSE_RECONNECT_TEST" in topic:
            finish_gate = self.controller.get_gate(rid, "finish")
            try:
                await asyncio.wait_for(finish_gate.wait(), timeout=20.0)
            except asyncio.TimeoutError:
                pass
        await emit(
            ProgressEvent(
                run_id=rid,
                event_type="stage_start",
                stage="synthesize",
                message="Writing cited report...",
                counters=ProgressCounters(searches=2, sources=2, claims=3, conflicts=1),
            )
        )

        report = build_completed_live_report(rid, topic, depth)
        if cancel_ctrl is not None:
            saved = await asyncio.to_thread(
                self.store.save_report,
                report,
                commit_gate=cancel_ctrl.commit_transaction,
            )
            if not saved:
                raise asyncio.CancelledError()
        else:
            await asyncio.to_thread(self.store.save_report, report)

        await emit(
            ProgressEvent(
                run_id=rid,
                event_type="run_complete",
                stage="complete",
                message=f"Research complete ({rid})",
                counters=ProgressCounters(searches=2, sources=2, claims=3, conflicts=1),
                payload={"run_id": rid},
            )
        )
        return report


def configure_mock_server(db_path: Path):
    """Wire the real FastAPI app with offline settings, seeded fixtures, and mocked pipeline."""
    db_path = validate_fresh_mock_db_path(db_path)

    for key in _PROVIDER_ENV_KEYS:
        os.environ.pop(key, None)
    os.environ["EVIDENTIA_DB_PATH"] = str(db_path)

    import evidentia.api.server as server_mod
    import evidentia.config as config_mod
    from evidentia.engine.pipeline import ResearchPipeline

    controller = _GateController()

    def _offline_settings() -> OfflineMockSettings:
        return OfflineMockSettings(_env_file=None, evidentia_db_path=str(db_path))

    config_mod.get_settings = _offline_settings  # type: ignore[assignment]
    server_mod.get_settings = _offline_settings  # type: ignore[assignment]
    server_mod.clear_storage_cache()

    def _mock_from_settings(settings: Settings) -> MockOfflinePipeline:
        return MockOfflinePipeline(settings, controller)

    ResearchPipeline.from_settings = classmethod(lambda cls, settings: _mock_from_settings(settings))  # type: ignore[assignment]

    # Seed deterministic fixture reports in temp SQLite
    store = TraceStore(Database.for_path(db_path))
    store.save_report(build_wide_gate_report())
    store.save_report(build_secondary_gate_report())

    # Deterministic barrier on /api/health so tests can prove metadata is still in-flight
    @server_mod.app.middleware("http")
    async def _deterministic_health_barrier(request, call_next):
        if request.url.path == "/api/health" and controller.health_hold_active:
            release_ev = controller.health_release_event
            controller.health_in_flight += 1
            try:
                if release_ev is not None:
                    try:
                        await asyncio.wait_for(release_ev.wait(), timeout=15.0)
                    except asyncio.TimeoutError:
                        pass
                response = await call_next(request)
                controller.health_completed_since_hold += 1
                return response
            finally:
                controller.health_in_flight = max(0, controller.health_in_flight - 1)
        return await call_next(request)

    @server_mod.app.post("/api/test-control/continue/{run_id}", include_in_schema=False)
    async def _continue_run(run_id: str) -> dict[str, Any]:
        controller.release(run_id, "continue")
        return {"run_id": run_id, "released": "continue"}

    @server_mod.app.post("/api/test-control/finish/{run_id}", include_in_schema=False)
    async def _finish_run(run_id: str) -> dict[str, Any]:
        controller.release(run_id, "finish")
        return {"run_id": run_id, "released": "finish"}

    @server_mod.app.post("/api/test-control/health-hold", include_in_schema=False)
    async def _arm_health_hold() -> dict[str, Any]:
        controller.arm_health_hold()
        return controller.health_state()

    @server_mod.app.get("/api/test-control/health-state", include_in_schema=False)
    async def _get_health_state() -> dict[str, Any]:
        return controller.health_state()

    @server_mod.app.post("/api/test-control/health-release", include_in_schema=False)
    async def _release_health_hold() -> dict[str, Any]:
        controller.release_health_hold()
        return controller.health_state()

    return server_mod.app, controller


async def _serve(host: str, port: int, db_path: Path) -> None:
    import uvicorn

    app, _ = configure_mock_server(db_path)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(128)
    bound_port = sock.getsockname()[1]

    config = uvicorn.Config(
        app,
        host=host,
        port=bound_port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)

    async def _announce_ready() -> None:
        while not server.started:
            await asyncio.sleep(0.02)
        print(f"READY http://{host}:{bound_port}", flush=True)

    announcer = asyncio.create_task(_announce_ready())
    try:
        await server.serve(sockets=[sock])
    finally:
        announcer.cancel()
        sock.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run offline mocked Evidentia workbench server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()

    if not is_loopback_host(args.host):
        print(f"ERROR: Refusing non-loopback bind host {args.host!r}", file=sys.stderr)
        return 2

    install_loopback_only_network_guard()

    temp_dir = Path(tempfile.mkdtemp(prefix="evidentia-browser-gate-"))
    db_path = temp_dir / "gate.db"

    try:
        asyncio.run(_serve(args.host, args.port, db_path))
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
