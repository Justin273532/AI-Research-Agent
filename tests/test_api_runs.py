"""API tests for live run streaming (replay + resume), status, cancellation, deletion, and SPA routes."""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from evidentia.api import server
from evidentia.models.events import ProgressEvent


def _client(tmp_path: Path, monkeypatch) -> TestClient:
    server._write_timestamps.clear()
    monkeypatch.setenv("EVIDENTIA_DB_PATH", str(tmp_path / "api_runs.db"))
    return TestClient(server.app, base_url="http://127.0.0.1:8000")


def _finished_run(run_id: str, n_events: int = 3) -> server.LiveRun:
    live = server.LiveRun(run_id, "Test topic")
    for i in range(n_events):
        live.push(ProgressEvent(run_id=run_id, event_type="stage_start", stage="search", message=f"event {i}"))
    live.finish("completed")
    return live


def test_stream_replays_full_log_and_resumes_from_last_event_id(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    server._live_runs["run_replay1"] = _finished_run("run_replay1")
    try:
        full = client.get("/api/research/run_replay1/stream").text
        assert "id: 0" in full and "id: 2" in full
        assert "event 0" in full and "event: end" in full

        # A browser reconnecting after event 1 only receives what it missed
        resumed = client.get("/api/research/run_replay1/stream", headers={"Last-Event-ID": "1"}).text
        assert "event 0" not in resumed and "event 1" not in resumed
        assert "event 2" in resumed

        # Multiple subscribers are allowed: the log is not consumed by the first reader
        again = client.get("/api/research/run_replay1/stream").text
        assert "event 0" in again
    finally:
        server._live_runs.pop("run_replay1", None)


def test_status_reports_live_and_saved_runs(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    server._live_runs["run_status1"] = _finished_run("run_status1", n_events=1)
    try:
        assert client.get("/api/research/run_status1/status").json()["status"] == "completed"
    finally:
        server._live_runs.pop("run_status1", None)

    seeded = client.post("/api/demo/seed").json()["run_id"]
    assert client.get(f"/api/research/{seeded}/status").json()["status"] == "completed"
    assert client.get("/api/research/run_missing1/status").status_code == 404


def test_cancel_stops_a_running_task(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)

    class _FakeTask:
        cancelled = False

        def cancel(self) -> None:
            self.cancelled = True

    live = server.LiveRun("run_cancel1", "Topic")
    fake = _FakeTask()
    live.task = fake  # type: ignore[assignment]
    server._live_runs["run_cancel1"] = live
    try:
        res = client.post("/api/research/run_cancel1/cancel")
        assert res.status_code == 200
        assert res.json()["status"] == "cancelling"
        assert fake.cancelled is True
        assert client.post("/api/research/run_nothere1/cancel").status_code == 404
    finally:
        server._live_runs.pop("run_cancel1", None)


def test_delete_run_removes_saved_report_and_blocks_running(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    run_id = client.post("/api/demo/seed").json()["run_id"]
    assert client.delete(f"/api/runs/{run_id}").json()["deleted"] is True
    assert client.get(f"/api/runs/{run_id}").status_code == 404
    assert client.delete(f"/api/runs/{run_id}").status_code == 404

    server._live_runs["run_busy0001"] = server.LiveRun("run_busy0001", "Busy")
    try:
        assert client.delete("/api/runs/run_busy0001").status_code == 409
    finally:
        server._live_runs.pop("run_busy0001", None)


def test_spa_routes_serve_the_workbench(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    for path in ("/", "/history", "/quality", "/runs/run_abcd1234"):
        res = client.get(path)
        assert res.status_code == 200, path
        assert "<div id=\"root\">" in res.text
    assert client.get("/runs/..%2Fetc").status_code == 404


def test_health_counts_all_saved_runs(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    client.post("/api/demo/seed")
    body = client.get("/api/health").json()
    assert body["saved_runs_count"] == 1
    assert "today" in body and "pdf_support" in body
    assert isinstance(body["max_sources_cap"], int)
    assert body["depth_budgets"]["deep"] == body["max_sources_cap"]


def test_health_default_settings_exposes_deep_14_budget(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    from evidentia.config import Settings

    db_path = tmp_path / "health_default.db"
    monkeypatch.setattr(
        server,
        "get_settings",
        lambda: Settings(_env_file=None, evidentia_db_path=str(db_path)),
    )
    client = TestClient(server.app, base_url="http://127.0.0.1:8000")
    body = client.get("/api/health").json()
    assert body["max_sources_cap"] == 14
    assert body["depth_budgets"] == {"quick": 5, "standard": 10, "deep": 14}


@pytest.mark.parametrize(
    ("cap", "expected_budgets"),
    [
        (2, {"quick": 2, "standard": 2, "deep": 2}),
        (6, {"quick": 5, "standard": 6, "deep": 6}),
        (10, {"quick": 5, "standard": 10, "deep": 10}),
        (14, {"quick": 5, "standard": 10, "deep": 14}),
        (20, {"quick": 5, "standard": 10, "deep": 20}),
    ],
)
def test_health_exposes_effective_depth_budgets_for_configured_cap(
    tmp_path: Path, monkeypatch, cap: int, expected_budgets: dict[str, int]
) -> None:
    from fastapi.testclient import TestClient
    from evidentia.config import Settings

    db_path = tmp_path / f"health_cap_{cap}.db"
    monkeypatch.setattr(
        server,
        "get_settings",
        lambda: Settings(evidentia_db_path=str(db_path), evidentia_max_sources=cap),
    )
    client = TestClient(server.app, base_url="http://127.0.0.1:8000")
    body = client.get("/api/health").json()
    assert body["max_sources_cap"] == cap
    assert body["depth_budgets"] == expected_budgets


def test_live_run_wakes_waiters_on_new_events() -> None:
    async def _scenario() -> bool:
        live = server.LiveRun("run_wake0001", "Topic")
        waiter = live.changed
        live.push(ProgressEvent(run_id="run_wake0001", event_type="stage_start", stage="search", message="x"))
        await asyncio.wait_for(waiter.wait(), timeout=1)
        return waiter.is_set() and not live.changed.is_set()

    assert asyncio.run(_scenario()) is True


async def test_pipeline_setup_failure_marks_run_failed(monkeypatch) -> None:
    from evidentia.config import Settings

    monkeypatch.setattr(server, "_live_runs", {})
    monkeypatch.setattr(server, "get_settings", lambda: Settings(gemini_api_key="dummy"))

    def fail_setup(_settings):
        raise RuntimeError("Mock initialization failed")

    monkeypatch.setattr(server.ResearchPipeline, "from_settings", fail_setup)
    result = await server.start_research(server.ResearchRequest(topic="Test setup"))
    live = server._live_runs[result["run_id"]]
    assert live.task is not None
    await live.task
    assert live.status == "failed"
    assert live.error == "Mock initialization failed"
    assert live.events[-1]["event_type"] == "run_error"
    assert server._running_research_count() == 0


async def test_prestart_cancellation_has_terminal_status(monkeypatch) -> None:
    from evidentia.config import Settings

    monkeypatch.setattr(server, "_live_runs", {})
    monkeypatch.setattr(server, "get_settings", lambda: Settings(gemini_api_key="dummy"))

    def never_setup(_settings):
        raise AssertionError("Cancelled task must not initialize providers")

    monkeypatch.setattr(server.ResearchPipeline, "from_settings", never_setup)
    result = await server.start_research(server.ResearchRequest(topic="Test cancellation"))
    live = server._live_runs[result["run_id"]]
    assert live.task is not None
    cancelled = server.cancel_research(result["run_id"])
    if inspect.isawaitable(cancelled):
        cancelled = await cancelled
    assert cancelled["status"] == "cancelling"
    with pytest.raises(asyncio.CancelledError):
        await live.task
    await asyncio.sleep(0)
    assert live.status == "cancelled"
    assert [ev["event_type"] for ev in live.events] == ["run_cancelled"]
    assert server._running_research_count() == 0


async def test_eval_cancelled_before_start_releases_slot(monkeypatch) -> None:
    from evidentia.config import Settings

    monkeypatch.setattr(server, "_eval_jobs", {})
    monkeypatch.setattr(server, "_running_eval_ids", set())
    monkeypatch.setattr(server, "get_settings", lambda: Settings(gemini_api_key="dummy"))
    tasks = []

    def capture_task(coro):
        task = asyncio.create_task(coro)
        tasks.append(task)
        return task

    monkeypatch.setattr(server, "_spawn_background", capture_task)
    result = await server.trigger_eval(server.EvalRunRequest())
    tasks[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await tasks[0]
    await asyncio.sleep(0)
    job = await server.get_eval_job(result["job_id"])
    assert job["status"] == "failed"
    assert job["error"] == "Evaluation was cancelled."
    assert not server._running_eval_ids


def test_malformed_origin_fails_closed(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    for origin in ("https://[", "http://localhost:bad", "http://user@localhost"):
        response = client.post("/api/demo/seed", headers={"Origin": origin})
        assert response.status_code == 403


def test_oversized_sse_cursor_does_not_crash(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    monkeypatch.setattr(server, "_live_runs", {"run_cursor1": _finished_run("run_cursor1")})
    response = client.get("/api/research/run_cursor1/stream", headers={"Last-Event-ID": "9" * 5000})
    assert response.status_code == 200
    assert "event 0" in response.text and "event: end" in response.text


def test_rate_limiter_evicts_expired_keys_and_bounds_distinct_clients(monkeypatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(server, "_monotonic", lambda: now[0])
    monkeypatch.setattr(server, "_write_timestamps", {})

    # Distinct clients accumulate within window, then evict cleanly after TTL
    for i in range(50):
        assert server._check_write_rate_limit(f"127.0.0.{i + 1}") is True
    assert len(server._write_timestamps) == 50

    now[0] += server._RATE_WINDOW_SECONDS + 1.0
    assert server._check_write_rate_limit("127.0.0.1") is True
    assert list(server._write_timestamps.keys()) == ["127.0.0.1"]

    # Excessive writes from one client are still rejected at the existing cap
    for _ in range(server._RATE_MAX_WRITES_PER_WINDOW - 1):
        assert server._check_write_rate_limit("127.0.0.1") is True
    assert server._check_write_rate_limit("127.0.0.1") is False

    # Hard cap on tracked distinct clients prevents unbounded memory growth within a window
    monkeypatch.setattr(server, "_write_timestamps", {})
    monkeypatch.setattr(server, "_RATE_MAX_TRACKED_CLIENTS", 5)
    for i in range(5):
        assert server._check_write_rate_limit(f"client-{i}") is True
    assert server._check_write_rate_limit("client-overflow") is False
    assert len(server._write_timestamps) == 5

    now[0] += server._RATE_WINDOW_SECONDS + 1.0
    assert server._check_write_rate_limit("client-overflow") is True
    assert list(server._write_timestamps.keys()) == ["client-overflow"]


def test_finished_runs_and_eval_jobs_evict_after_ttl_while_live_jobs_remain(tmp_path: Path, monkeypatch) -> None:
    now = [2000.0]
    monkeypatch.setattr(server, "_monotonic", lambda: now[0])
    client = _client(tmp_path, monkeypatch)

    live_run = server.LiveRun("run_live001", "Still running")
    done_run = _finished_run("run_done001", n_events=2)
    monkeypatch.setattr(server, "_live_runs", {"run_live001": live_run, "run_done001": done_run})
    monkeypatch.setattr(server, "_running_eval_ids", {"eval_live001"})
    monkeypatch.setattr(
        server,
        "_eval_jobs",
        {
            "eval_live001": {
                "job_id": "eval_live001",
                "status": "running",
                "result": None,
                "error": None,
                "updated_at": now[0],
            },
            "eval_done001": {
                "job_id": "eval_done001",
                "status": "completed",
                "result": {"eval_id": "eval_1"},
                "error": None,
                "updated_at": now[0],
            },
        },
    )

    # Advance past finished-run TTL (600s) but before eval TTL (1800s)
    now[0] += server._FINISHED_RUN_TTL_SECONDS + 1.0
    assert client.get("/api/research/run_done001/status").status_code == 404
    assert "run_done001" not in server._live_runs
    assert "run_live001" in server._live_runs
    assert client.get("/api/research/run_live001/status").json()["status"] == "running"
    assert client.get("/api/evals/jobs/eval_done001").status_code == 200

    # Advance past eval TTL (1800s): finished eval is evicted while both live jobs remain
    now[0] += server._EVAL_JOB_TTL_SECONDS
    assert client.get("/api/evals/jobs/eval_done001").status_code == 404
    assert "eval_done001" not in server._eval_jobs
    assert "run_live001" in server._live_runs
    assert "eval_live001" in server._eval_jobs


def test_finished_run_and_eval_capacity_caps_evict_oldest_terminal_only(monkeypatch) -> None:
    now = [3000.0]
    monkeypatch.setattr(server, "_monotonic", lambda: now[0])
    monkeypatch.setattr(server, "_MAX_FINISHED_RUNS", 3)
    monkeypatch.setattr(server, "_MAX_FINISHED_EVAL_JOBS", 2)

    runs: dict[str, server.LiveRun] = {"run_active": server.LiveRun("run_active", "Active")}
    for i in range(5):
        now[0] += 1.0
        runs[f"run_fin_{i}"] = _finished_run(f"run_fin_{i}", n_events=1)
    monkeypatch.setattr(server, "_live_runs", runs)

    evals: dict[str, dict] = {
        "eval_active": {
            "job_id": "eval_active",
            "status": "running",
            "result": None,
            "error": None,
            "updated_at": 3000.0,
        }
    }
    for i in range(4):
        now[0] += 1.0
        evals[f"eval_fin_{i}"] = {
            "job_id": f"eval_fin_{i}",
            "status": "completed",
            "result": None,
            "error": None,
            "updated_at": now[0],
        }
    monkeypatch.setattr(server, "_running_eval_ids", {"eval_active"})
    monkeypatch.setattr(server, "_eval_jobs", evals)

    server._cleanup_stale_state()
    assert set(server._live_runs.keys()) == {"run_active", "run_fin_2", "run_fin_3", "run_fin_4"}
    assert set(server._eval_jobs.keys()) == {"eval_active", "eval_fin_2", "eval_fin_3"}


async def test_idle_ttl_housekeeping_uses_one_shot_timer_without_busy_loop(monkeypatch) -> None:
    now = [5000.0]
    monkeypatch.setattr(server, "_monotonic", lambda: now[0])
    monkeypatch.setattr(server, "_write_timestamps", {})
    monkeypatch.setattr(server, "_live_runs", {})
    monkeypatch.setattr(server, "_eval_jobs", {})
    monkeypatch.setattr(server, "_running_eval_ids", set())
    server._cancel_housekeeping_timer()

    loop = asyncio.get_running_loop()
    scheduled: list[tuple[float, object]] = []
    real_call_later = loop.call_later

    class _FakeHandle:
        def __init__(self, cb) -> None:
            self.cb = cb
            self._cancelled = False

        def cancel(self) -> None:
            self._cancelled = True

        def cancelled(self) -> bool:
            return self._cancelled

    def _capture_call_later(delay, callback, *args):
        if callback is server._on_housekeeping_timer:
            handle = _FakeHandle(callback)
            scheduled.append((delay, handle))
            return handle
        return real_call_later(delay, callback, *args)

    monkeypatch.setattr(loop, "call_later", _capture_call_later)

    run1 = server.LiveRun("run_idle1", "Topic 1")
    server._live_runs["run_idle1"] = run1
    run1.finish("completed")
    assert len(scheduled) == 1
    assert scheduled[0][0] == pytest.approx(server._FINISHED_RUN_TTL_SECONDS + 0.05, abs=0.1)

    # A second run finishing later reuses the earlier one-shot timer (debounced, no busy loop)
    now[0] += 10.0
    run2 = server.LiveRun("run_idle2", "Topic 2")
    server._live_runs["run_idle2"] = run2
    run2.finish("completed")
    assert len(scheduled) == 1

    # Advance fake clock past both TTLs and fire the single callback: evicts both and stops arming
    now[0] += server._FINISHED_RUN_TTL_SECONDS + 5.0
    server._on_housekeeping_timer()
    assert server._live_runs == {}
    assert server._housekeeping_handle is None
    assert len(scheduled) == 1


async def test_concurrent_health_observation_does_not_mutate_or_fail_under_registry_updates(
    tmp_path: Path, monkeypatch
) -> None:
    now = [6000.0]
    monkeypatch.setattr(server, "_monotonic", lambda: now[0])
    monkeypatch.setenv("EVIDENTIA_DB_PATH", str(tmp_path / "health_conc.db"))
    server._cancel_housekeeping_timer()

    expired = _finished_run("run_exp_ro", n_events=1)
    active = server.LiveRun("run_keep_ro", "Active Run")
    monkeypatch.setattr(server, "_live_runs", {"run_exp_ro": expired, "run_keep_ro": active})
    now[0] += server._FINISHED_RUN_TTL_SECONDS + 10.0

    # Health observation must be read-only (does not mutate _live_runs) and only reports active runs
    before_keys = set(server._live_runs.keys())
    snap = await server.health()
    assert set(server._live_runs.keys()) == before_keys
    assert [r["run_id"] for r in snap["running_research"]] == ["run_keep_ro"]

    # Concurrent health reads alongside rapid registry mutations must never raise RuntimeError
    async def _mutate_registry() -> None:
        for i in range(25):
            rid = f"run_mut_{i}"
            run = server.LiveRun(rid, f"Topic {i}")
            server._live_runs[rid] = run
            await asyncio.sleep(0)
            run.push(ProgressEvent(run_id=rid, event_type="stage_start", stage="search", message="go"))
            run.finish("completed")
            await asyncio.sleep(0)
            server._live_runs.pop(rid, None)

    results = await asyncio.gather(_mutate_registry(), *[server.health() for _ in range(15)])
    health_responses = results[1:]
    assert all(r["status"] == "ok" for r in health_responses)
    assert all(
        all(item["status"] == "running" for item in r["running_research"])
        for r in health_responses
    )
    server._cancel_housekeeping_timer()


def test_sse_cursor_resume_validation_and_started_at_epoch_seconds_contract(
    tmp_path: Path, monkeypatch
) -> None:
    client = _client(tmp_path, monkeypatch)
    run = _finished_run("run_cursor2", n_events=4)
    server._live_runs["run_cursor2"] = run
    try:
        # Status reports authoritative started_at in Unix epoch seconds (not milliseconds)
        status_body = client.get("/api/research/run_cursor2/status").json()
        assert isinstance(status_body["started_at"], (int, float))
        assert 1_500_000_000 < status_body["started_at"] < 4_000_000_000

        # `?from=2` skips 0 and 1, emitting only id: 2 and id: 3 + end
        from2 = client.get("/api/research/run_cursor2/stream?from=2").text
        assert "id: 0" not in from2 and "id: 1" not in from2
        assert "id: 2" in from2 and "id: 3" in from2 and "event: end" in from2

        # `Last-Event-ID: 0` skips id: 0 and resumes at id: 1
        last0 = client.get("/api/research/run_cursor2/stream", headers={"Last-Event-ID": "0"}).text
        assert "id: 0" not in last0 and "id: 1" in last0 and "id: 3" in last0

        # Combined `?from=1` + `Last-Event-ID: 1` takes max(1, 2) = 2
        combined_a = client.get("/api/research/run_cursor2/stream?from=1", headers={"Last-Event-ID": "1"}).text
        assert "id: 0" not in combined_a and "id: 1" not in combined_a and "id: 2" in combined_a

        # Combined `?from=4` + `Last-Event-ID: 0` takes max(4, 1) = 4 -> emits end only, zero duplicates
        combined_b = client.get("/api/research/run_cursor2/stream?from=4", headers={"Last-Event-ID": "0"}).text
        assert "id: 0" not in combined_b and "id: 3" not in combined_b and "event: end" in combined_b

        # Non-ASCII digits and oversized/malformed values are rejected by parser directly and over HTTP
        assert server._parse_sse_last_event_id("١٢٣") is None
        assert server._parse_sse_last_event_id("9" * 21) is None
        for bad_header in ("-1", "+2", "abc", "1.5", "9" * 500):
            resp = client.get(
                "/api/research/run_cursor2/stream?from=2",
                headers={"Last-Event-ID": bad_header},
            )
            assert resp.status_code == 200
            assert "id: 1" not in resp.text and "id: 2" in resp.text

        # Invalid `?from` query parameters are rejected with 422
        for bad_from in ("-1", "abc", str(server._MAX_SSE_FROM_INDEX + 1)):
            assert client.get(f"/api/research/run_cursor2/stream?from={bad_from}").status_code == 422
    finally:
        server._live_runs.pop("run_cursor2", None)
