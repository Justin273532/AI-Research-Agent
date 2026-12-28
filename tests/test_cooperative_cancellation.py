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


async def test_cancel_pipeline_without_explicit_event_before_sqlite_commit_rolls_back(
    tmp_path: Path,
) -> None:
    """Cancelling pipeline.run() without an explicit cancel_event while held before COMMIT must roll back."""
    db = Database(tmp_path / "rollback_before_commit.db")
    settings = Settings(_env_file=None, evidentia_db_path=str(tmp_path / "rollback_before_commit.db"))
    store = TraceStore(db)

    entered_before_commit = threading.Event()
    release_worker = threading.Event()
    worker_finished = threading.Event()
    commit_outcomes: list[bool] = []

    orig_save = store.save_report

    def _paused_before_commit(report, *, commit_gate=None) -> bool:
        def _wrapped_gate(commit_tx):
            entered_before_commit.set()
            release_worker.wait(timeout=5.0)
            assert commit_gate is not None
            return commit_gate(commit_tx)

        try:
            outcome = orig_save(report, commit_gate=_wrapped_gate)
            commit_outcomes.append(outcome)
            return outcome
        finally:
            worker_finished.set()

    store.save_report = _paused_before_commit  # type: ignore[method-assign]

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
                    url="https://example.org/pre-commit-cancel",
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

    # Deliberately omit cancel_event to verify every run creates and synchronizes its own controller
    run_task = asyncio.create_task(
        pipeline.run(
            "Cancel before SQLite commit without explicit event",
            depth="quick",
            use_cache=False,
            enable_skeptic=False,
            run_id="run_precom01",
        )
    )
    assert await asyncio.to_thread(entered_before_commit.wait, 5.0)

    t0 = time.perf_counter()
    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run_task, timeout=1.0)
    assert (time.perf_counter() - t0) * 1000 < 500.0

    # Release the held SQLite save worker and confirm transaction rolled back cleanly
    release_worker.set()
    assert await asyncio.to_thread(worker_finished.wait, 5.0)

    assert commit_outcomes == [False]
    assert store.get_report("run_precom01") is None
    assert store.get_steps("run_precom01") == []
    assert store.count_runs() == 0


async def test_api_cancel_before_sqlite_commit_rolls_back_without_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """API cancel arriving before COMMIT must roll back atomically without calling delete_run()."""
    db_path = tmp_path / "api_pre_commit_cancel.db"
    db = Database(db_path)
    settings = Settings(_env_file=None, gemini_api_key="dummy", evidentia_db_path=str(db_path))
    store = TraceStore(db)

    entered_before_commit = threading.Event()
    release_worker = threading.Event()
    worker_finished = threading.Event()
    orig_save = store.save_report

    def _paused_before_commit(report, *, commit_gate=None) -> bool:
        def _wrapped_gate(commit_tx):
            entered_before_commit.set()
            release_worker.wait(timeout=5.0)
            assert commit_gate is not None
            return commit_gate(commit_tx)

        try:
            return orig_save(report, commit_gate=_wrapped_gate)
        finally:
            worker_finished.set()

    def _forbid_delete(_run_id: str) -> bool:
        raise AssertionError("Transactional rollback must not rely on post-save delete_run()")

    store.save_report = _paused_before_commit  # type: ignore[method-assign]
    store.delete_run = _forbid_delete  # type: ignore[method-assign]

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
                    url="https://example.org/api-pre-commit",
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
            trace_store=store,
        )

    monkeypatch.setattr(server, "_live_runs", {})
    monkeypatch.setattr(server, "get_settings", lambda: settings)
    monkeypatch.setattr(server.ResearchPipeline, "from_settings", staticmethod(_build_pipeline))

    started = await server.start_research(
        server.ResearchRequest(topic="API cancel before commit", depth="quick", use_cache=False, enable_skeptic=False)
    )
    run_id = started["run_id"]
    live = server._live_runs[run_id]

    assert await asyncio.to_thread(entered_before_commit.wait, 5.0)
    cancel_resp = await server.cancel_research(run_id)
    assert cancel_resp == {"run_id": run_id, "status": "cancelling"}
    assert live.task is not None
    await asyncio.wait_for(live.task, timeout=1.0)
    assert live.status == "cancelled"

    release_worker.set()
    assert await asyncio.to_thread(worker_finished.wait, 5.0)

    assert live.status == "cancelled"
    assert store.get_report(run_id) is None
    assert store.get_steps(run_id) == []


async def test_cancel_after_sqlite_commit_preserves_completed_status_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When SQLite COMMIT completes before cancel arrives, both API and direct pipeline stay completed."""
    # --- Part 1: API cancel arriving right after COMMIT completes (before save worker returns) ---
    db_path = tmp_path / "post_commit_api.db"
    db = Database(db_path)
    settings = Settings(_env_file=None, gemini_api_key="dummy", evidentia_db_path=str(db_path))
    store = TraceStore(db)

    committed_ready = threading.Event()
    release_after_commit = threading.Event()
    orig_save = store.save_report

    def _paused_after_commit(report, *, commit_gate=None) -> bool:
        def _wrapped_gate(commit_tx):
            assert commit_gate is not None
            committed = commit_gate(commit_tx)
            committed_ready.set()
            release_after_commit.wait(timeout=5.0)
            return committed

        return orig_save(report, commit_gate=_wrapped_gate)

    store.save_report = _paused_after_commit  # type: ignore[method-assign]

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
                    url="https://example.org/post-commit",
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
            trace_store=store,
        )

    monkeypatch.setattr(server, "_live_runs", {})
    monkeypatch.setattr(server, "get_settings", lambda: settings)
    monkeypatch.setattr(server.ResearchPipeline, "from_settings", staticmethod(_build_pipeline))

    started = await server.start_research(
        server.ResearchRequest(topic="API cancel after commit", depth="quick", use_cache=False, enable_skeptic=False)
    )
    run_id = started["run_id"]
    live = server._live_runs[run_id]

    assert await asyncio.to_thread(committed_ready.wait, 5.0)
    # Cancel arrives after COMMIT succeeded: must NOT cancel or delete; must preserve completed!
    cancel_resp = await server.cancel_research(run_id)
    assert cancel_resp == {"run_id": run_id, "status": "completed"}
    assert live.status == "completed"

    release_after_commit.set()
    assert live.task is not None
    await asyncio.wait_for(live.task, timeout=2.0)

    assert live.status == "completed"
    assert all(ev["event_type"] != "run_cancelled" for ev in live.events)
    saved_report = store.get_report(run_id)
    assert saved_report is not None
    assert saved_report.run_id == run_id
    assert len(store.get_steps(run_id)) >= 1

    # --- Part 2: Direct pipeline.run() task cancelled right after COMMIT succeeded ---
    db2 = Database(tmp_path / "post_commit_direct.db")
    settings2 = Settings(_env_file=None, evidentia_db_path=str(tmp_path / "post_commit_direct.db"))
    store2 = TraceStore(db2)
    committed_ready_2 = threading.Event()
    release_after_commit_2 = threading.Event()
    orig_save_2 = store2.save_report

    def _paused_after_commit_2(report, *, commit_gate=None) -> bool:
        def _wrapped_gate(commit_tx):
            assert commit_gate is not None
            committed = commit_gate(commit_tx)
            committed_ready_2.set()
            release_after_commit_2.wait(timeout=5.0)
            return committed

        return orig_save_2(report, commit_gate=_wrapped_gate)

    store2.save_report = _paused_after_commit_2  # type: ignore[method-assign]
    pipeline2 = ResearchPipeline(
        settings=settings2,
        router=LLMRouter(
            fast_providers=[_InstantLLM()],
            deep_providers=[_InstantLLM()],
            min_interval_seconds=0.0,
            retry_base_delay=0.0,
        ),
        retrieval=RetrievalManager(cache=ResearchCache(db2), connectors={"duckduckgo": _InstantSearch()}),
        trace_store=store2,
    )

    direct_task = asyncio.create_task(
        pipeline2.run(
            "Direct task cancel after commit",
            depth="quick",
            use_cache=False,
            enable_skeptic=False,
            run_id="run_postcom2",
        )
    )
    assert await asyncio.to_thread(committed_ready_2.wait, 5.0)
    direct_task.cancel()
    # Give event loop a turn to deliver CancelledError to the shielded await, then release worker
    await asyncio.sleep(0)
    release_after_commit_2.set()
    returned_report = await asyncio.wait_for(direct_task, timeout=2.0)

    assert returned_report.run_id == "run_postcom2"
    assert store2.get_report("run_postcom2") is not None
    assert len(store2.get_steps("run_postcom2")) >= 1


async def test_slow_commit_never_blocks_event_loop_heartbeat_during_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 350 ms slow SQLite COMMIT must never freeze the event loop while cancel is called."""
    db_path = tmp_path / "slow_commit_heartbeat.db"
    db = Database(db_path)
    settings = Settings(_env_file=None, gemini_api_key="dummy", evidentia_db_path=str(db_path))
    store = TraceStore(db)

    commit_entered = threading.Event()
    orig_save = store.save_report

    def _slow_commit_save(report, *, commit_gate=None) -> bool:
        def _wrapped_gate(commit_tx):
            def _slow_tx() -> None:
                commit_entered.set()
                time.sleep(0.35)
                commit_tx()

            assert commit_gate is not None
            return commit_gate(_slow_tx)

        return orig_save(report, commit_gate=_wrapped_gate)

    store.save_report = _slow_commit_save  # type: ignore[method-assign]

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
                    url="https://example.org/slow-commit",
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
            trace_store=store,
        )

    monkeypatch.setattr(server, "_live_runs", {})
    monkeypatch.setattr(server, "get_settings", lambda: settings)
    monkeypatch.setattr(server.ResearchPipeline, "from_settings", staticmethod(_build_pipeline))

    started = await server.start_research(
        server.ResearchRequest(topic="Slow commit non-blocking cancel", depth="quick", use_cache=False, enable_skeptic=False)
    )
    run_id = started["run_id"]
    live = server._live_runs[run_id]

    assert await asyncio.to_thread(commit_entered.wait, 5.0)

    # Measure 10 ms event-loop heartbeat while cancel_research runs concurrently with the 350 ms COMMIT
    ticks = 0
    max_gap_ms = 0.0
    stop_probe = False

    async def _heartbeat() -> None:
        nonlocal ticks, max_gap_ms
        last = time.perf_counter()
        while not stop_probe:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            ticks += 1
            max_gap_ms = max(max_gap_ms, (now - last) * 1000)
            last = now

    probe = asyncio.create_task(_heartbeat())
    try:
        cancel_resp = await server.cancel_research(run_id)
    finally:
        stop_probe = True
        await probe

    assert live.task is not None
    await asyncio.wait_for(live.task, timeout=2.0)

    # Event loop stayed completely responsive during the 350 ms slow commit (never frozen for 350 ms)
    assert ticks >= 10
    assert max_gap_ms < 150.0
    # Commit won atomically: completed status and saved report preserved
    assert cancel_resp == {"run_id": run_id, "status": "completed"}
    assert live.status == "completed"
    assert store.get_report(run_id) is not None

    # Also verify: if an in-flight slow commit FAILS while cancel is pending, cancel wins cleanly
    from evidentia.cancellation import RunCancelController

    ctrl = RunCancelController()
    entered_fail = threading.Event()

    def _failing_commit() -> None:
        entered_fail.set()
        time.sleep(0.1)
        raise RuntimeError("simulated commit failure")

    worker = asyncio.create_task(asyncio.to_thread(ctrl.commit_transaction, _failing_commit))
    assert await asyncio.to_thread(entered_fail.wait, 2.0)
    cancel_won = await ctrl.request_cancel_async()
    with pytest.raises(RuntimeError, match="simulated commit failure"):
        await worker
    assert cancel_won is True
    assert ctrl.is_cancelled is True
    assert ctrl.is_committed is False


async def test_double_cancellation_during_inflight_commit_resolves_definitively(
    tmp_path: Path,
) -> None:
    """Cancelling a pipeline task twice during an in-flight COMMIT must still settle consistently."""
    # --- Case 1: In-flight slow COMMIT succeeds under double cancellation -> returns report ---
    db = Database(tmp_path / "double_cancel_commit.db")
    settings = Settings(_env_file=None, evidentia_db_path=str(tmp_path / "double_cancel_commit.db"))
    store = TraceStore(db)

    commit_entered = threading.Event()
    release_commit = threading.Event()
    orig_save = store.save_report

    def _held_commit_save(report, *, commit_gate=None) -> bool:
        def _wrapped_gate(commit_tx):
            def _slow_tx() -> None:
                commit_entered.set()
                release_commit.wait(timeout=5.0)
                commit_tx()

            assert commit_gate is not None
            return commit_gate(_slow_tx)

        return orig_save(report, commit_gate=_wrapped_gate)

    store.save_report = _held_commit_save  # type: ignore[method-assign]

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
                    url="https://example.org/double-cancel",
                    snippet="Solid summary.",
                    provider=self.name,
                    raw_content="Laboratory cells achieved 400 Wh/kg in controlled tests. " * 6,
                )
            ]

    pipeline = ResearchPipeline(
        settings=settings,
        router=LLMRouter(
            fast_providers=[_InstantLLM()],
            deep_providers=[_InstantLLM()],
            min_interval_seconds=0.0,
            retry_base_delay=0.0,
        ),
        retrieval=RetrievalManager(cache=ResearchCache(db), connectors={"duckduckgo": _InstantSearch()}),
        trace_store=store,
    )

    run_task = asyncio.create_task(
        pipeline.run(
            "Double cancellation during commit",
            depth="quick",
            use_cache=False,
            enable_skeptic=False,
            run_id="run_dblcom01",
        )
    )
    assert await asyncio.to_thread(commit_entered.wait, 5.0)

    # Deliver TWO cancellations while COMMIT is in flight (plus a third for good measure)
    run_task.cancel()
    await asyncio.sleep(0.01)
    assert not run_task.done()
    run_task.cancel()
    await asyncio.sleep(0.01)
    assert not run_task.done()
    run_task.cancel()
    await asyncio.sleep(0.01)

    release_commit.set()
    returned_report = await asyncio.wait_for(run_task, timeout=2.0)

    assert returned_report.run_id == "run_dblcom01"
    saved = store.get_report("run_dblcom01")
    assert saved is not None
    assert saved.run_id == "run_dblcom01"

    # --- Case 2: In-flight COMMIT fails & rolls back under double cancellation -> raises CancelledError ---
    db2 = Database(tmp_path / "double_cancel_rollback.db")
    settings2 = Settings(_env_file=None, evidentia_db_path=str(tmp_path / "double_cancel_rollback.db"))
    store2 = TraceStore(db2)

    commit_entered_2 = threading.Event()
    release_commit_2 = threading.Event()
    orig_save_2 = store2.save_report

    def _failing_commit_save(report, *, commit_gate=None) -> bool:
        def _wrapped_gate(commit_tx):
            def _fail_tx() -> None:
                commit_entered_2.set()
                release_commit_2.wait(timeout=5.0)
                raise RuntimeError("simulated SQLite commit failure")

            assert commit_gate is not None
            return commit_gate(_fail_tx)

        return orig_save_2(report, commit_gate=_wrapped_gate)

    store2.save_report = _failing_commit_save  # type: ignore[method-assign]
    pipeline2 = ResearchPipeline(
        settings=settings2,
        router=LLMRouter(
            fast_providers=[_InstantLLM()],
            deep_providers=[_InstantLLM()],
            min_interval_seconds=0.0,
            retry_base_delay=0.0,
        ),
        retrieval=RetrievalManager(cache=ResearchCache(db2), connectors={"duckduckgo": _InstantSearch()}),
        trace_store=store2,
    )

    run_task_2 = asyncio.create_task(
        pipeline2.run(
            "Double cancellation during failing commit",
            depth="quick",
            use_cache=False,
            enable_skeptic=False,
            run_id="run_dblrb002",
        )
    )
    assert await asyncio.to_thread(commit_entered_2.wait, 5.0)

    run_task_2.cancel()
    await asyncio.sleep(0.01)
    run_task_2.cancel()
    await asyncio.sleep(0.01)

    release_commit_2.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run_task_2, timeout=2.0)

    assert store2.get_report("run_dblrb002") is None
    assert store2.get_steps("run_dblrb002") == []
