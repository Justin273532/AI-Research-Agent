"""API tests for live run streaming (replay + resume), status, cancellation, deletion, and SPA routes."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from evidentia.api import server
from evidentia.models.events import ProgressEvent


def _client(tmp_path: Path, monkeypatch) -> TestClient:
    server._write_timestamps.clear()
    monkeypatch.setenv("EVIDENTIA_DB_PATH", str(tmp_path / "api_runs.db"))
    return TestClient(server.app)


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


def test_live_run_wakes_waiters_on_new_events() -> None:
    async def _scenario() -> bool:
        live = server.LiveRun("run_wake0001", "Topic")
        waiter = live.changed
        live.push(ProgressEvent(run_id="run_wake0001", event_type="stage_start", stage="search", message="x"))
        await asyncio.wait_for(waiter.wait(), timeout=1)
        return waiter.is_set() and not live.changed.is_set()

    assert asyncio.run(_scenario()) is True
