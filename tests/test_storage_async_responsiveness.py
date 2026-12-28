"""Offline regression tests for storage init reuse, DB isolation, and async responsiveness (M2-07)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import os
from pathlib import Path
import sqlite3
import threading
import time

from fastapi.testclient import TestClient
import httpx
import pytest

from evidentia.api import server
from evidentia.api.demo_data import build_demo_report
from evidentia.models.schemas import AuthorityTier, EvalSuiteReport
from evidentia.retrieval import extractor
from evidentia.storage.database import Database


def test_database_reuses_schema_init_per_path_and_reinitializes_on_delete_or_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Database.reset_schema_cache()
    init_calls: list[str] = []
    orig_init_schema = Database._init_schema

    def _counting_init(self: Database) -> None:
        init_calls.append(str(self.db_path))
        orig_init_schema(self)

    monkeypatch.setattr(Database, "_init_schema", _counting_init)

    db_a = tmp_path / "a.db"
    db_b = tmp_path / "b.db"

    # 10 repeated for_path lookups against the same file run _init_schema exactly once
    first = Database.for_path(db_a)
    for _ in range(9):
        assert Database.for_path(db_a) is first
    assert init_calls == [str(db_a)]

    # Distinct DB path initializes independently
    second = Database.for_path(db_b)
    assert second is not first
    assert init_calls == [str(db_a), str(db_b)]

    # Deleting db_a and reopening via for_path must re-run _init_schema cleanly (no "no such table" error)
    db_a.unlink()
    for sidecar in (Path(f"{db_a}-wal"), Path(f"{db_a}-shm")):
        if sidecar.exists():
            sidecar.unlink()
    recreated = Database.for_path(db_a)
    assert recreated is not first
    assert len(init_calls) == 3
    with recreated.connect() as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"search_cache", "page_cache", "page_cache_meta", "research_runs", "research_steps", "eval_runs"} <= tables

    # Replacing db_a with a new file (new inode) also triggers schema init
    replacement = tmp_path / "replacement.db"
    sqlite3.connect(replacement).close()
    os.replace(replacement, db_a)
    replaced = Database.for_path(db_a)
    assert replaced is not recreated
    assert len(init_calls) == 4

    # In-memory DB always initializes fresh
    mem_a = Database.for_path(":memory:")
    mem_b = Database.for_path(":memory:")
    assert mem_a is not mem_b
    assert len(init_calls) == 6


def test_server_repeated_crud_and_health_reuses_storage_and_isolates_db_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Database.reset_schema_cache()
    server.clear_storage_cache()
    init_calls: list[str] = []
    orig_init_schema = Database._init_schema

    def _counting_init(self: Database) -> None:
        init_calls.append(str(self.db_path))
        orig_init_schema(self)

    monkeypatch.setattr(Database, "_init_schema", _counting_init)

    db_a = tmp_path / "server_a.db"
    db_b = tmp_path / "server_b.db"
    monkeypatch.setenv("EVIDENTIA_DB_PATH", str(db_a))

    with TestClient(server.app, base_url="http://127.0.0.1:8000") as client:
        assert client.get("/api/health").status_code == 200
        seed = client.post("/api/demo/seed")
        assert seed.status_code == 200
        run_id = seed.json()["run_id"]
        assert client.get("/api/runs").status_code == 200
        assert len(client.get("/api/runs").json()) == 1
        assert client.get(f"/api/runs/{run_id}").status_code == 200
        assert client.get(f"/api/research/{run_id}/status").status_code == 200
        assert client.get("/api/evals").status_code == 200
        assert client.post("/api/cache/clear?expired_only=true").status_code == 200
        assert client.get("/api/health").status_code == 200

        # Across 10 CRUD/status endpoints against db_a, schema initialization ran ONCE
        assert init_calls == [str(db_a)]

        # Switching EVIDENTIA_DB_PATH to db_b isolates completely and initializes db_b once
        monkeypatch.setenv("EVIDENTIA_DB_PATH", str(db_b))
        assert client.get("/api/health").json()["saved_runs_count"] == 0
        assert client.get("/api/runs").json() == []
        assert init_calls == [str(db_a), str(db_b)]


def test_server_reused_storage_never_shares_sqlite_connections_across_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Database.reset_schema_cache()
    server.clear_storage_cache()
    db_path = tmp_path / "concurrent_threads.db"
    monkeypatch.setenv("EVIDENTIA_DB_PATH", str(db_path))

    conn_owner_threads: list[tuple[int, int]] = []
    orig_connect = sqlite3.connect

    def _tracking_connect(*args, **kwargs):
        conn = orig_connect(*args, **kwargs)
        conn_owner_threads.append((id(conn), threading.get_ident()))
        return conn

    monkeypatch.setattr(sqlite3, "connect", _tracking_connect)

    def _worker(idx: int) -> str:
        cache, store = server._get_storage()
        cache.set_page(
            url=f"https://example.org/thread-{idx}",
            title=f"Thread {idx}",
            domain="example.org",
            authority_tier=AuthorityTier.GENERAL_WEB,
            cleaned_text=f"Body text written cleanly by worker thread {idx}.",
        )
        got = cache.get_page(f"https://example.org/thread-{idx}")
        assert got is not None and got["title"] == f"Thread {idx}"
        assert store.count_runs() >= 0
        return got["title"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_worker, range(12)))

    assert len(results) == 12
    # Each SQLite connection is created and owned within one worker thread
    assert len(conn_owner_threads) >= 12


async def test_slow_pipeline_initialization_in_api_jobs_does_not_block_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Database.reset_schema_cache()
    server.clear_storage_cache()
    server._live_runs.clear()
    server._eval_jobs.clear()
    server._running_eval_ids.clear()
    server._write_timestamps.clear()

    monkeypatch.setenv("EVIDENTIA_DB_PATH", str(tmp_path / "slow_init.db"))
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-key-for-offline-probe")

    loop_thread_id = threading.get_ident()
    init_threads: list[int] = []
    init_started = threading.Event()

    class _FakePipeline:
        async def run(self, topic: str, **kwargs):
            return build_demo_report()

    def _slow_from_settings(settings):
        init_threads.append(threading.get_ident())
        init_started.set()
        time.sleep(0.15)  # Simulate slow storage / client initialization
        return _FakePipeline()

    async def _fake_eval_suite(pipeline, **kwargs):
        return EvalSuiteReport(
            eval_id="eval_probe01",
            suite_name="Probe",
            average_composite_score=95.0,
            average_fact_recall=0.95,
            average_citation_integrity=1.0,
            contradiction_accuracy=1.0,
            results=[],
        )

    monkeypatch.setattr(server.ResearchPipeline, "from_settings", staticmethod(_slow_from_settings))
    monkeypatch.setattr(server, "run_eval_suite", _fake_eval_suite)

    ticks = 0
    max_gap_ms = 0.0
    stop_probe = False

    async def _heartbeat() -> None:
        nonlocal ticks, max_gap_ms
        last = time.perf_counter()
        while not stop_probe:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            if init_started.is_set():
                ticks += 1
                max_gap_ms = max(max_gap_ms, (now - last) * 1000)
            last = now

    probe_task = asyncio.create_task(_heartbeat())
    try:
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
            r1 = await client.post("/api/research", json={"topic": "Event loop probe test", "depth": "quick"})
            assert r1.status_code == 200
            run_id = r1.json()["run_id"]

            r2 = await client.post("/api/evals/run", json={"limit": 1, "depth": "quick"})
            assert r2.status_code == 200
            job_id = r2.json()["job_id"]

            # Wait until both jobs finish while the event loop probe runs concurrently
            deadline = time.perf_counter() + 5.0
            while time.perf_counter() < deadline:
                s1 = (await client.get(f"/api/research/{run_id}/status")).json()["status"]
                s2 = (await client.get(f"/api/evals/jobs/{job_id}")).json()["status"]
                if s1 == "completed" and s2 == "completed":
                    break
                await asyncio.sleep(0.01)

            assert (await client.get(f"/api/research/{run_id}/status")).json()["status"] == "completed"
            assert (await client.get(f"/api/evals/jobs/{job_id}")).json()["status"] == "completed"
    finally:
        stop_probe = True
        await probe_task
        server._live_runs.clear()
        server._eval_jobs.clear()
        server._running_eval_ids.clear()

    # Both pipeline initializations ran off the event loop thread
    assert len(init_threads) == 2
    assert all(tid != loop_thread_id for tid in init_threads)
    # Event loop kept ticking smoothly during the 150ms blocking init (never frozen for 150ms)
    assert ticks >= 5
    assert max_gap_ms < 110.0


async def test_fetch_and_extract_page_offloads_html_parsing_with_bounded_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_html = (
        '<html><head><title>Synthetic Benchmark Article</title>'
        '<meta property="article:published_time" content="2026-02-01T00:00:00Z"></head>'
        '<body><article><p>Solid-state sulfide electrolytes achieved 400 Wh/kg in controlled tests.</p></article>'
        "</body></html>"
    ).encode("utf-8")

    # Verify real single-pass HTML bundle produces accurate text, title, and date provenance
    text, title, extracted_date = extractor._extract_html_bundle(sample_html.decode("utf-8"))
    assert "400 Wh/kg" in text
    assert title == "Synthetic Benchmark Article"
    assert extracted_date.date == "2026-02-01"
    assert extracted_date.provenance == "published"

    class _FakeResp:
        status_code = 200
        headers = {"content-type": "text/html; charset=utf-8", "content-encoding": "identity"}
        encoding = "utf-8"

        async def aiter_bytes(self):
            yield sample_html

    @asynccontextmanager
    async def _fake_pinned_get(*args, **kwargs):
        yield _FakeResp()

    async def _fake_resolve(url: str):
        return ("example.org", ("93.184.216.34",))

    monkeypatch.setattr(extractor, "_pinned_get", _fake_pinned_get)
    monkeypatch.setattr(extractor, "resolve_public_url", _fake_resolve)

    loop_thread_id = threading.get_ident()
    active_lock = threading.Lock()
    active = 0
    max_active = 0
    worker_threads: list[int] = []
    orig_bundle = extractor._extract_html_bundle

    def _instrumented_bundle(raw_text: str, max_chars: int = extractor.MAX_PAGE_CHARS):
        nonlocal active, max_active
        worker_threads.append(threading.get_ident())
        with active_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.06)  # Controlled synthetic parse time
            return orig_bundle(raw_text, max_chars=max_chars)
        finally:
            with active_lock:
                active -= 1

    monkeypatch.setattr(extractor, "_extract_html_bundle", _instrumented_bundle)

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
        pages = await asyncio.gather(
            *(extractor.fetch_and_extract_page(f"https://example.org/doc-{i}") for i in range(8))
        )
    finally:
        stop_probe = True
        await probe

    assert len(pages) == 8
    assert all(p.title == "Synthetic Benchmark Article" and p.published_date == "2026-02-01" for p in pages)
    assert all(tid != loop_thread_id for tid in worker_threads)
    assert 1 <= max_active <= extractor.EXTRACT_MAX_CONCURRENCY
    assert ticks >= 5
    assert max_gap_ms < 80.0


def test_server_parallel_initial_get_storage_returns_single_atomic_handle_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Database.reset_schema_cache()
    server.clear_storage_cache()
    db_path = tmp_path / "atomic_storage_init.db"
    monkeypatch.setenv("EVIDENTIA_DB_PATH", str(db_path))

    # Synchronize all threads at the exact start of _get_storage() and add a brief delay inside
    # ResearchCache.__init__ so any non-atomic publication race reliably manifests.
    workers = 8
    start_barrier = threading.Barrier(workers)
    orig_cache_init = server.ResearchCache.__init__
    cache_inits = 0
    cache_init_lock = threading.Lock()

    def _slow_cache_init(self, *args, **kwargs):
        nonlocal cache_inits
        time.sleep(0.03)
        with cache_init_lock:
            cache_inits += 1
        orig_cache_init(self, *args, **kwargs)

    monkeypatch.setattr(server.ResearchCache, "__init__", _slow_cache_init)

    def _caller(_idx: int):
        start_barrier.wait(timeout=5.0)
        return server._get_storage()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pairs = list(pool.map(_caller, range(workers)))

    caches = {id(c) for c, _ in pairs}
    stores = {id(s) for _, s in pairs}
    dbs = {id(c.db) for c, _ in pairs}
    assert len(caches) == 1
    assert len(stores) == 1
    assert len(dbs) == 1
    assert cache_inits == 1


async def test_extraction_worker_cap_holds_across_cancellation_and_pdf_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling or timing out 4 extractions must NOT allow 4 new tasks to exceed max 4 workers."""
    sample_html = b"<html><head><title>Cap Test</title></head><body><p>Valid body text here.</p></body></html>"
    sample_pdf = b"%PDF-1.4 synthetic"

    class _FakeResp:
        status_code = 200
        encoding = "utf-8"

        def __init__(self, body: bytes, content_type: str) -> None:
            self._body = body
            self.headers = {"content-type": content_type, "content-encoding": "identity"}

        async def aiter_bytes(self):
            yield self._body

    @asynccontextmanager
    async def _fake_pinned_get(logical_url, *args, **kwargs):
        if str(logical_url).endswith(".pdf"):
            yield _FakeResp(sample_pdf, "application/pdf")
        else:
            yield _FakeResp(sample_html, "text/html; charset=utf-8")

    async def _fake_resolve(url: str):
        return ("example.org", ("93.184.216.34",))

    monkeypatch.setattr(extractor, "_pinned_get", _fake_pinned_get)
    monkeypatch.setattr(extractor, "resolve_public_url", _fake_resolve)

    # --- Part 1: Cancel 4 in-flight HTML extractions, then immediately launch 4 more ---
    first_wave_gate = threading.Event()
    all_four_entered = threading.Event()
    active_lock = threading.Lock()
    active = 0
    max_active = 0
    started_count = 0

    def _gated_html_bundle(raw_text: str, max_chars: int = extractor.MAX_PAGE_CHARS):
        nonlocal active, max_active, started_count
        with active_lock:
            active += 1
            started_count += 1
            my_seq = started_count
            max_active = max(max_active, active)
            if started_count == extractor.EXTRACT_MAX_CONCURRENCY:
                all_four_entered.set()
        try:
            if my_seq <= extractor.EXTRACT_MAX_CONCURRENCY:
                first_wave_gate.wait(timeout=5.0)
            return ("Extracted body text from worker.", "Cap Test", extractor.ExtractedDate("2026-01-01", "published"))
        finally:
            with active_lock:
                active -= 1

    monkeypatch.setattr(extractor, "_extract_html_bundle", _gated_html_bundle)

    first_tasks = [
        asyncio.create_task(extractor.fetch_and_extract_page(f"https://example.org/cancel-{i}"))
        for i in range(extractor.EXTRACT_MAX_CONCURRENCY)
    ]
    assert await asyncio.to_thread(all_four_entered.wait, 5.0)

    # Cancel all 4 tasks; cancellation must return promptly without waiting for first_wave_gate!
    t_cancel = time.perf_counter()
    for t in first_tasks:
        t.cancel()
    cancelled_results = await asyncio.gather(*first_tasks, return_exceptions=True)
    cancel_ms = (time.perf_counter() - t_cancel) * 1000
    assert all(isinstance(r, asyncio.CancelledError) for r in cancelled_results)
    assert cancel_ms < 200.0

    # Launch 4 new HTML extractions while the first 4 worker threads are STILL blocked on first_wave_gate
    second_tasks = [
        asyncio.create_task(extractor.fetch_and_extract_page(f"https://example.org/next-{i}"))
        for i in range(extractor.EXTRACT_MAX_CONCURRENCY)
    ]
    await asyncio.sleep(0.05)
    with active_lock:
        assert max_active == extractor.EXTRACT_MAX_CONCURRENCY
        assert active == extractor.EXTRACT_MAX_CONCURRENCY

    # Release first wave -> second wave runs and completes without ever exceeding EXTRACT_MAX_CONCURRENCY
    first_wave_gate.set()
    second_pages = await asyncio.gather(*second_tasks)
    assert all(p.title == "Cap Test" for p in second_pages)
    assert max_active == extractor.EXTRACT_MAX_CONCURRENCY

    # --- Part 2: Time out 4 in-flight PDF extractions, then immediately launch 4 more ---
    monkeypatch.setattr(extractor, "_PDF_EXTRACT_MIN_TIMEOUT", 0.04)
    pdf_gate = threading.Event()
    pdf_four_entered = threading.Event()
    pdf_active = 0
    pdf_max_active = 0
    pdf_started = 0

    def _gated_pdf_bundle(data: bytes, *, max_pages: int = extractor.MAX_PDF_PAGES):
        nonlocal pdf_active, pdf_max_active, pdf_started
        with active_lock:
            pdf_active += 1
            pdf_started += 1
            my_seq = pdf_started
            pdf_max_active = max(pdf_max_active, pdf_active)
            if pdf_started == extractor.EXTRACT_MAX_CONCURRENCY:
                pdf_four_entered.set()
        try:
            if my_seq <= extractor.EXTRACT_MAX_CONCURRENCY:
                pdf_gate.wait(timeout=5.0)
            return ("Extracted PDF text.", "PDF Cap", extractor.ExtractedDate("2026-01-01", "created"))
        finally:
            with active_lock:
                pdf_active -= 1

    monkeypatch.setattr(extractor, "_extract_pdf_bundle", _gated_pdf_bundle)

    # First 4 PDF calls time out (returning empty FetchedPage) while threads remain occupied
    timed_out_pages = await asyncio.gather(
        *(
            extractor.fetch_and_extract_page(f"https://example.org/slow-{i}.pdf", timeout=0.02)
            for i in range(extractor.EXTRACT_MAX_CONCURRENCY)
        )
    )
    assert await asyncio.to_thread(pdf_four_entered.wait, 5.0)
    assert all(p.text == "" for p in timed_out_pages)

    # Launch 4 new PDF extractions while the timed-out threads are STILL holding the 4 slots
    next_pdf_tasks = [
        asyncio.create_task(extractor.fetch_and_extract_page(f"https://example.org/ok-{i}.pdf", timeout=2.0))
        for i in range(extractor.EXTRACT_MAX_CONCURRENCY)
    ]
    await asyncio.sleep(0.05)
    with active_lock:
        assert pdf_max_active == extractor.EXTRACT_MAX_CONCURRENCY
        assert pdf_active == extractor.EXTRACT_MAX_CONCURRENCY

    pdf_gate.set()
    next_pdf_pages = await asyncio.gather(*next_pdf_tasks)
    assert all(p.title == "PDF Cap" for p in next_pdf_pages)
    assert pdf_max_active == extractor.EXTRACT_MAX_CONCURRENCY
