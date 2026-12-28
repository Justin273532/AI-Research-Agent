"""Offline regression tests for cooperative cancellation and bounded blocking cleanup (M2-09)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
import pytest

from evidentia.api import server
from evidentia.cancellation import cancellation_scope
from evidentia.config import Settings
from evidentia.engine.pipeline import ResearchPipeline
from evidentia.llm.base import BaseLLMProvider, LLMResponse, TaskRole
from evidentia.llm.providers import GeminiProvider
from evidentia.llm.router import LLMRouter
from evidentia.models.events import ProgressEvent
from evidentia.models.schemas import SearchResult
from evidentia.retrieval import extractor
from evidentia.retrieval.base import BaseSearchConnector
from evidentia.retrieval.manager import RetrievalManager
from evidentia.retrieval.web_search import DuckDuckGoConnector
from evidentia.storage.cache import ResearchCache
from evidentia.storage.database import Database
from evidentia.storage.trace_store import TraceStore


def _make_stage_payload(system_prompt: str) -> str:
    if "target_clusters" in system_prompt:
        return json.dumps(
            {
                "topic_summary": "Cooperative cancel topic",
                "target_clusters": ["Core"],
                "queries": [
                    {"query": "alpha query", "angle": "core", "connectors": ["web"]},
                    {"query": "beta query", "angle": "alt", "connectors": ["web"]},
                ],
            }
        )
    if "verbatim_quote" in system_prompt:
        return json.dumps(
            {
                "claims": [
                    {
                        "statement": "Laboratory cells achieved 400 Wh/kg.",
                        "verbatim_quote": "Laboratory cells achieved 400 Wh/kg in controlled tests.",
                        "topic_cluster": "Core",
                        "confidence": 0.9,
                    }
                ]
            }
        )
    if "vulnerabilities_noticed" in system_prompt:
        return json.dumps({"vulnerabilities_noticed": "none", "counter_queries": []})
    if "edges" in system_prompt and "conflicts" in system_prompt:
        return json.dumps({"edges": [], "conflicts": []})
    return json.dumps(
        {
            "executive_summary": "Summary [S1].",
            "sections": [
                {
                    "heading": "Findings",
                    "content_markdown": "Verified finding [S1].",
                    "source_ids": ["S1"],
                    "claim_ids": ["S1_C1"],
                }
            ],
        }
    )


async def test_cancel_mid_run_async_provider_stops_subsequent_stages_and_prevents_late_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "cancel_async.db"
    db = Database(db_path)
    settings = Settings(_env_file=None, gemini_api_key="dummy", evidentia_db_path=str(db_path))

    planner_started = asyncio.Event()
    stages_invoked: list[str] = []
    search_calls = 0

    class _DelayedAsyncProvider(BaseLLMProvider):
        name = "delayed-async"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2) -> LLMResponse:
            if "target_clusters" in system_prompt:
                stages_invoked.append("planner")
                planner_started.set()
                await asyncio.sleep(5.0)
            else:
                stages_invoked.append("later_stage")
            return LLMResponse(text=_make_stage_payload(system_prompt), provider=self.name, model=self.model)

    class _CountingSearch(BaseSearchConnector):
        name = "duckduckgo"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            nonlocal search_calls
            search_calls += 1
            return []

    def _build_pipeline(_settings: Settings) -> ResearchPipeline:
        router = LLMRouter(
            fast_providers=[_DelayedAsyncProvider()],
            deep_providers=[_DelayedAsyncProvider()],
            min_interval_seconds=0.0,
            retry_base_delay=0.0,
        )
        return ResearchPipeline(
            settings=settings,
            router=router,
            retrieval=RetrievalManager(cache=ResearchCache(db), connectors={"duckduckgo": _CountingSearch()}),
            trace_store=TraceStore(db),
        )

    monkeypatch.setattr(server, "_live_runs", {})
    monkeypatch.setattr(server, "get_settings", lambda: settings)
    monkeypatch.setattr(server.ResearchPipeline, "from_settings", staticmethod(_build_pipeline))

    started = await server.start_research(server.ResearchRequest(topic="Cooperative async cancellation"))
    run_id = started["run_id"]
    live = server._live_runs[run_id]

    await asyncio.wait_for(planner_started.wait(), timeout=2.0)

    t0 = time.perf_counter()
    cancel_resp = await server.cancel_research(run_id)
    assert cancel_resp == {"run_id": run_id, "status": "cancelling"}
    assert live.task is not None
    await asyncio.wait_for(live.task, timeout=1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert elapsed_ms < 500.0
    assert live.status == "cancelled"
    assert live.events[-1]["event_type"] == "run_cancelled"
    assert "usage" in live.events[-1]["message"].lower()
    assert stages_invoked == ["planner"]
    assert search_calls == 0
    assert TraceStore(db).get_report(run_id) is None

    # Terminal state is immutable: late success/failure/event pushes must NOT overwrite cancelled
    assert live.finish("completed") is False
    assert live.finish("failed", "late error") is False
    assert live.push(ProgressEvent(run_id=run_id, event_type="run_complete", stage="complete", message="late")) is False
    assert live.status == "cancelled"
    assert live.events[-1]["event_type"] == "run_cancelled"
    # Repeat cancel after settle returns terminal status idempotently
    assert await server.cancel_research(run_id) == {"run_id": run_id, "status": "cancelled"}


async def test_cancel_mid_search_cancels_pending_sibling_tasks_and_skips_hydration_and_claims(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "cancel_search.db")
    settings = Settings(_env_file=None, evidentia_db_path=str(tmp_path / "cancel_search.db"))

    llm_calls: list[str] = []
    sibling_cancelled = asyncio.Event()
    slow_search_started = asyncio.Event()

    class _FastPlannerLLM(BaseLLMProvider):
        name = "fast-planner"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2) -> LLMResponse:
            stage = "planner" if "target_clusters" in system_prompt else "later"
            llm_calls.append(stage)
            return LLMResponse(text=_make_stage_payload(system_prompt), provider=self.name, model=self.model)

    class _MixedSpeedSearch(BaseSearchConnector):
        name = "duckduckgo"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            if "beta" in query:
                slow_search_started.set()
                try:
                    await asyncio.sleep(5.0)
                except asyncio.CancelledError:
                    sibling_cancelled.set()
                    raise
            return [
                SearchResult(
                    title="Fast Hit",
                    url="https://example.org/fast",
                    snippet="Fast snippet.",
                    provider=self.name,
                    raw_content="Laboratory cells achieved 400 Wh/kg in controlled tests. " * 6,
                )
            ]

    router = LLMRouter(
        fast_providers=[_FastPlannerLLM()],
        deep_providers=[_FastPlannerLLM()],
        min_interval_seconds=0.0,
        retry_base_delay=0.0,
    )
    pipeline = ResearchPipeline(
        settings=settings,
        router=router,
        retrieval=RetrievalManager(cache=ResearchCache(db), connectors={"duckduckgo": _MixedSpeedSearch()}),
        trace_store=TraceStore(db),
    )

    cancel_event = threading.Event()
    run_task = asyncio.create_task(
        pipeline.run("Sibling search cancellation", depth="quick", use_cache=False, cancel_event=cancel_event)
    )
    await asyncio.wait_for(slow_search_started.wait(), timeout=2.0)

    t0 = time.perf_counter()
    cancel_event.set()
    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run_task, timeout=1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert elapsed_ms < 500.0
    assert sibling_cancelled.is_set()
    assert llm_calls == ["planner"]


async def test_cancel_after_settle_preserves_completed_and_failed_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "cancel_after_settle.db"
    db = Database(db_path)
    settings = Settings(_env_file=None, gemini_api_key="dummy", evidentia_db_path=str(db_path))

    class _InstantLLM(BaseLLMProvider):
        name = "instant"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2) -> LLMResponse:
            return LLMResponse(text=_make_stage_payload(system_prompt), provider=self.name, model=self.model)

    class _InstantSearch(BaseSearchConnector):
        name = "duckduckgo"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            return [
                SearchResult(
                    title="Solid Source",
                    url="https://example.org/solid",
                    snippet="Solid summary.",
                    provider=self.name,
                    raw_content="Laboratory cells achieved 400 Wh/kg in controlled tests. " * 6,
                )
            ]

    def _build_pipeline(_settings: Settings) -> ResearchPipeline:
        router = LLMRouter(
            fast_providers=[_InstantLLM()],
            deep_providers=[_InstantLLM()],
            min_interval_seconds=0.0,
            retry_base_delay=0.0,
        )
        return ResearchPipeline(
            settings=settings,
            router=router,
            retrieval=RetrievalManager(cache=ResearchCache(db), connectors={"duckduckgo": _InstantSearch()}),
            trace_store=TraceStore(db),
        )

    monkeypatch.setattr(server, "_live_runs", {})
    monkeypatch.setattr(server, "get_settings", lambda: settings)
    monkeypatch.setattr(server.ResearchPipeline, "from_settings", staticmethod(_build_pipeline))

    started = await server.start_research(
        server.ResearchRequest(topic="Settle before cancel", depth="quick", use_cache=False, enable_skeptic=False)
    )
    run_id = started["run_id"]
    live = server._live_runs[run_id]
    assert live.task is not None
    await asyncio.wait_for(live.task, timeout=5.0)

    assert live.status == "completed"
    assert TraceStore(db).get_report(run_id) is not None

    # Late cancel after completion must return "completed" and keep saved report intact
    cancel_resp = await server.cancel_research(run_id)
    assert cancel_resp == {"run_id": run_id, "status": "completed"}
    assert live.status == "completed"
    assert TraceStore(db).get_report(run_id) is not None
    assert all(ev["event_type"] != "run_cancelled" for ev in live.events)


async def test_cancel_during_blocking_provider_reaches_terminal_promptly_and_blocks_later_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "cancel_blocking.db"
    db = Database(db_path)
    settings = Settings(_env_file=None, gemini_api_key="dummy", evidentia_db_path=str(db_path))

    thread_entered = threading.Event()
    release_thread = threading.Event()
    thread_exited = threading.Event()
    later_calls = 0

    class _BlockingSyncGeminiStub:
        def generate_content(self, **_kwargs):
            thread_entered.set()
            # Bounded blocking wait (simulates in-flight sync call finishing shortly after cancel)
            release_thread.wait(timeout=1.5)
            thread_exited.set()
            return SimpleNamespace(text=_make_stage_payload("target_clusters"), usage_metadata=None)

    class _GuardBackupProvider(BaseLLMProvider):
        name = "backup-never"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2) -> LLMResponse:
            nonlocal later_calls
            later_calls += 1
            return LLMResponse(text=_make_stage_payload(system_prompt), provider=self.name, model=self.model)

    def _build_pipeline(_settings: Settings) -> ResearchPipeline:
        gemini = GeminiProvider(api_key="AIzaDummyKey", model="gemini-mock", name="gemini-flash")
        # Legacy sync-only stub exercises the bounded to_thread path
        gemini._client = SimpleNamespace(models=_BlockingSyncGeminiStub())
        backup = _GuardBackupProvider()
        router = LLMRouter(
            fast_providers=[gemini, backup],
            deep_providers=[gemini, backup],
            min_interval_seconds=0.0,
            retry_base_delay=0.0,
        )
        return ResearchPipeline(
            settings=settings,
            router=router,
            retrieval=RetrievalManager(cache=ResearchCache(db), connectors={}),
            trace_store=TraceStore(db),
        )

    monkeypatch.setattr(server, "_live_runs", {})
    monkeypatch.setattr(server, "get_settings", lambda: settings)
    monkeypatch.setattr(server.ResearchPipeline, "from_settings", staticmethod(_build_pipeline))

    started = await server.start_research(server.ResearchRequest(topic="Blocking thread cancellation"))
    run_id = started["run_id"]
    live = server._live_runs[run_id]

    assert await asyncio.to_thread(thread_entered.wait, 2.0)

    t0 = time.perf_counter()
    cancel_resp = await server.cancel_research(run_id)
    assert cancel_resp == {"run_id": run_id, "status": "cancelling"}
    assert live.task is not None
    await asyncio.wait_for(live.task, timeout=1.0)
    cancel_ms = (time.perf_counter() - t0) * 1000

    # Prompt terminal transition even while blocking worker thread hasn't exited yet
    assert cancel_ms < 500.0
    assert live.status == "cancelled"
    assert not thread_exited.is_set()

    # Release the blocking worker thread and confirm bounded exit + zero late stage or overwrite
    release_thread.set()
    assert await asyncio.to_thread(thread_exited.wait, 2.0)
    await asyncio.sleep(0.05)

    assert live.status == "cancelled"
    assert later_calls == 0
    assert TraceStore(db).get_report(run_id) is None


async def test_gemini_provider_uses_native_aio_and_cancels_without_failover() -> None:
    aio_entered = asyncio.Event()
    aio_cancelled = asyncio.Event()
    backup_calls = 0

    class _FakeAioModels:
        async def generate_content(self, *, model, contents, config):
            aio_entered.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                aio_cancelled.set()
                raise

    class _NeverBackup(BaseLLMProvider):
        name = "backup"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2) -> LLMResponse:
            nonlocal backup_calls
            backup_calls += 1
            return LLMResponse(text="nope", provider=self.name, model=self.model)

    gemini = GeminiProvider(api_key="AIzaDummyKey", model="gemini-3.5-flash", name="gemini-flash")
    gemini._client = SimpleNamespace(aio=SimpleNamespace(models=_FakeAioModels()))
    router = LLMRouter(deep_providers=[gemini, _NeverBackup()], min_interval_seconds=0.0, retry_base_delay=0.0)

    task = asyncio.create_task(
        router.generate_text(role=TaskRole.DEEP_REASON, system_prompt="sys", user_prompt="usr")
    )
    await asyncio.wait_for(aio_entered.wait(), timeout=2.0)

    t0 = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert elapsed_ms < 300.0
    assert aio_cancelled.is_set()
    assert backup_calls == 0


async def test_duckduckgo_connector_passes_bounded_timeout_and_skips_when_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_timeouts: list[int | None] = []
    instantiated = 0

    class _FakeDDGS:
        def __init__(self, timeout=None, **_kwargs):
            nonlocal instantiated
            instantiated += 1
            observed_timeouts.append(timeout)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def text(self, query, max_results=5):
            return [{"title": "Hit", "href": "https://example.org/ddg", "body": "Body text"}]

    fake_mod = ModuleType("ddgs")
    fake_mod.DDGS = _FakeDDGS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ddgs", fake_mod)

    connector = DuckDuckGoConnector(timeout=7.2)
    results = await connector.search("test query", max_results=2)
    assert len(results) == 1
    assert observed_timeouts == [8]

    # When cancel_event is already set, DDGS must not even be instantiated
    cancel_event = threading.Event()
    cancel_event.set()
    with cancellation_scope(cancel_event):
        with pytest.raises(asyncio.CancelledError):
            await connector.search("should not run", max_results=2)
    assert instantiated == 1


def test_pdf_extraction_stops_cooperatively_between_pages_on_cancel_and_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages_read: list[int] = []
    cancel_event = threading.Event()

    class _FakePage:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def extract_text(self) -> str:
            pages_read.append(self.idx)
            if self.idx == 2:
                cancel_event.set()
            return f"Page {self.idx} text"

    class _FakePdfReader:
        is_encrypted = False
        metadata = None

        def __init__(self, _stream) -> None:
            self.pages = [_FakePage(i) for i in range(1, 21)]

    fake_pypdf = ModuleType("pypdf")
    fake_pypdf.PdfReader = _FakePdfReader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)

    text, title, extracted_date = extractor._extract_pdf_bundle(
        b"%PDF-1.4 fake",
        max_pages=20,
        stop_check=cancel_event.is_set,
    )
    assert text == ""
    assert title is None
    assert extracted_date.date is None
    assert pages_read == [1, 2]

    # Expired monotonic deadline stops immediately before reading any pages
    pages_read.clear()
    text2, _, _ = extractor._extract_pdf_bundle(
        b"%PDF-1.4 fake",
        max_pages=20,
        deadline=time.monotonic() - 1.0,
    )
    assert text2 == ""
    assert pages_read == []


async def test_cancel_during_save_report_deletes_ghost_report_and_raises_cancelled(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "cancel_during_save.db")
    settings = Settings(_env_file=None, evidentia_db_path=str(tmp_path / "cancel_during_save.db"))
    store = TraceStore(db)
    cancel_event = threading.Event()

    orig_save = store.save_report

    def _raced_save(report) -> None:
        orig_save(report)
        # Simulate cancel arriving mid-SQLite save
        cancel_event.set()

    store.save_report = _raced_save  # type: ignore[method-assign]

    class _InstantLLM(BaseLLMProvider):
        name = "instant"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2) -> LLMResponse:
            return LLMResponse(text=_make_stage_payload(system_prompt), provider=self.name, model=self.model)

    class _InstantSearch(BaseSearchConnector):
        name = "duckduckgo"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            return [
                SearchResult(
                    title="Solid Source",
                    url="https://example.org/raced",
                    snippet="Solid summary.",
                    provider=self.name,
                    raw_content="Laboratory cells achieved 400 Wh/kg in controlled tests. " * 6,
                )
            ]

    router = LLMRouter(
        fast_providers=[_InstantLLM()],
        deep_providers=[_InstantLLM()],
        min_interval_seconds=0.0,
        retry_base_delay=0.0,
    )
    pipeline = ResearchPipeline(
        settings=settings,
        router=router,
        retrieval=RetrievalManager(cache=ResearchCache(db), connectors={"duckduckgo": _InstantSearch()}),
        trace_store=store,
    )

    with pytest.raises(asyncio.CancelledError):
        await pipeline.run(
            "Race during save",
            depth="quick",
            use_cache=False,
            enable_skeptic=False,
            run_id="run_race0001",
            cancel_event=cancel_event,
        )

    assert store.get_report("run_race0001") is None
