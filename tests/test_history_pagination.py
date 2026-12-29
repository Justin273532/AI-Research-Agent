"""Regression tests for M3-04 stable searchable history pagination."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from fastapi.testclient import TestClient

from evidentia.api import server
from evidentia.config import Settings
from evidentia.models.schemas import ResearchReport
from evidentia.storage.database import Database
from evidentia.storage.trace_store import TraceStore, decode_runs_cursor, encode_runs_cursor


def _make_client_and_store(tmp_path: Path, monkeypatch) -> tuple[TestClient, TraceStore]:
    db_path = tmp_path / "history_pagination.db"
    monkeypatch.setattr(
        server,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            evidentia_db_path=str(db_path),
            gemini_api_key="",
            groq_api_key="",
            openrouter_api_key="",
        ),
    )
    server.clear_storage_cache()
    db = Database(db_path)
    store = TraceStore(db)
    client = TestClient(server.app, base_url="http://127.0.0.1:8000")
    return client, store


def _seed_synthetic_runs(store: TraceStore, rows: list[tuple[str, str, str]]) -> None:
    """Bulk-insert lightweight synthetic ResearchReports with exact (run_id, topic, created_at)."""
    with store.db.connect(immediate=True) as conn:
        for run_id, topic, created_at in rows:
            report = ResearchReport(
                run_id=run_id,
                topic=topic,
                depth="standard",
                created_at=created_at,
                executive_summary=f"Summary for {topic}",
                overall_consensus=0.85,
            )
            conn.execute(
                """
                INSERT INTO research_runs (
                    run_id, topic, depth, created_at, overall_consensus,
                    sources_count, conflicts_count, report_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    topic,
                    "standard",
                    created_at,
                    0.85,
                    2,
                    0,
                    report.model_dump_json(),
                ),
            )


def test_history_pagination_reaches_and_searches_beyond_200_reports_with_zero_duplicates(
    tmp_path: Path, monkeypatch
) -> None:
    client, store = _make_client_and_store(tmp_path, monkeypatch)

    # Seed 245 synthetic reports, including 100 sharing an identical timestamp and a unique oldest item
    rows: list[tuple[str, str, str]] = []
    for i in range(245):
        run_id = f"run_{i:04d}"
        if i == 0:
            topic = "Legacy Archive Needle: Cold Fusion 1989"
            created_at = "2026-01-01T00:00:00+00:00"
        elif 10 <= i < 110:
            # 100 tied timestamps to verify deterministic run_id tie-breaker
            topic = f"Tied Battery Study #{i:03d}"
            created_at = "2026-06-15T12:00:00+00:00"
        else:
            topic = f"General Research Topic #{i:03d}"
            created_at = f"2026-06-{(i % 28) + 1:02d}T{(i % 24):02d}:{(i % 60):02d}:00+00:00"
        rows.append((run_id, topic, created_at))
    _seed_synthetic_runs(store, rows)

    expected_order = [
        r[0] for r in sorted(rows, key=lambda row: (row[2], row[0]), reverse=True)
    ]

    # Walk every page via /api/history with limit=25
    collected: list[str] = []
    cursor: str | None = None
    pages = 0
    while True:
        params = {"limit": 25}
        if cursor is not None:
            params["cursor"] = cursor
        res = client.get("/api/history", params=params)
        assert res.status_code == 200
        body = res.json()
        assert body["total_count"] == 245
        assert body["matching_count"] == 245
        collected.extend(item["run_id"] for item in body["items"])
        pages += 1
        if not body["has_more"]:
            assert body["next_cursor"] is None
            break
        assert isinstance(body["next_cursor"], str) and body["next_cursor"]
        cursor = body["next_cursor"]
        assert pages <= 15

    assert pages == 10
    assert len(collected) == 245
    assert len(set(collected)) == 245
    assert collected == expected_order

    # Oldest item (245th, unreachable under the old 200-row cap) is directly searchable server-side
    needle = client.get("/api/history", params={"q": "cold fusion 1989", "limit": 25})
    assert needle.status_code == 200
    needle_body = needle.json()
    assert needle_body["total_count"] == 245
    assert needle_body["matching_count"] == 1
    assert needle_body["has_more"] is False
    assert needle_body["next_cursor"] is None
    assert [item["run_id"] for item in needle_body["items"]] == ["run_0000"]

    # Searching the 100 tied-timestamp reports paginates deterministically without duplicates or misses
    tied_ids: list[str] = []
    cursor = None
    while True:
        params = {"q": "Tied Battery", "limit": 30}
        if cursor is not None:
            params["cursor"] = cursor
        res = client.get("/api/history", params=params)
        assert res.status_code == 200
        body = res.json()
        assert body["total_count"] == 245
        assert body["matching_count"] == 100
        tied_ids.extend(item["run_id"] for item in body["items"])
        if not body["has_more"]:
            break
        cursor = body["next_cursor"]

    expected_tied = [f"run_{i:04d}" for i in range(109, 9, -1)]
    assert tied_ids == expected_tied


def test_history_pagination_escapes_like_wildcards_and_resists_sqli(
    tmp_path: Path, monkeypatch
) -> None:
    client, store = _make_client_and_store(tmp_path, monkeypatch)
    _seed_synthetic_runs(
        store,
        [
            ("run_pct1", "Solar efficiency hits 100% milestone", "2026-07-01T00:00:00+00:00"),
            ("run_pct2", "Solar efficiency hits 1000 watts", "2026-07-01T00:00:00+00:00"),
            ("run_und1", "Project alpha_beta review", "2026-07-01T00:00:00+00:00"),
            ("run_und2", "Project alphaXbeta review", "2026-07-01T00:00:00+00:00"),
            ("run_bsl1", r"Windows path C:\data\cache", "2026-07-01T00:00:00+00:00"),
        ],
    )

    pct = client.get("/api/history", params={"q": "100%"}).json()
    assert [r["run_id"] for r in pct["items"]] == ["run_pct1"]
    assert pct["matching_count"] == 1

    und = client.get("/api/history", params={"q": "alpha_beta"}).json()
    assert [r["run_id"] for r in und["items"]] == ["run_und1"]
    assert und["matching_count"] == 1

    bsl = client.get("/api/history", params={"q": r"C:\data"}).json()
    assert [r["run_id"] for r in bsl["items"]] == ["run_bsl1"]
    assert bsl["matching_count"] == 1

    sqli = client.get("/api/history", params={"q": "'; DROP TABLE research_runs; --"})
    assert sqli.status_code == 200
    assert sqli.json()["items"] == []
    assert sqli.json()["total_count"] == 5


def test_history_pagination_remains_stable_after_deletes_and_rejects_bad_cursors(
    tmp_path: Path, monkeypatch
) -> None:
    client, store = _make_client_and_store(tmp_path, monkeypatch)
    same_ts = "2026-08-01T10:00:00+00:00"
    _seed_synthetic_runs(
        store,
        [(f"run_{i:02d}", f"Topic {i:02d}", same_ts) for i in range(1, 11)],
    )

    # Page 1 gets run_10, run_09, run_08, run_07
    p1 = client.get("/api/history", params={"limit": 4}).json()
    assert [r["run_id"] for r in p1["items"]] == ["run_10", "run_09", "run_08", "run_07"]
    cursor_p2 = p1["next_cursor"]
    assert cursor_p2 is not None

    # Delete anchor row run_07 from page 1 -> page 2 cursor still starts cleanly at run_06 (zero dupes/skips)
    assert client.delete("/api/runs/run_07").status_code == 200
    p2 = client.get("/api/history", params={"limit": 4, "cursor": cursor_p2}).json()
    assert [r["run_id"] for r in p2["items"]] == ["run_06", "run_05", "run_04", "run_03"]
    assert p2["total_count"] == 9

    # Exact multiple boundary: delete run_01 so 2 items remain (run_02, run_01 -> only run_02)
    p3 = client.get("/api/history", params={"limit": 2, "cursor": p2["next_cursor"]}).json()
    assert [r["run_id"] for r in p3["items"]] == ["run_02", "run_01"]
    assert p3["has_more"] is False
    assert p3["next_cursor"] is None

    # Reject malformed/tampered cursors and out-of-range query parameters
    bad_shape = base64.urlsafe_b64encode(json.dumps({"c": same_ts}).encode()).decode().rstrip("=")
    for bad_cursor in ("!!!invalid!!!", "abc", bad_shape):
        res = client.get("/api/history", params={"cursor": bad_cursor})
        assert res.status_code == 400, bad_cursor

    assert client.get("/api/history", params={"limit": 0}).status_code == 422
    assert client.get("/api/history", params={"limit": 101}).status_code == 422
    assert client.get("/api/history", params={"q": "x" * 201}).status_code == 422

    # Round-trip cursor encode/decode contract
    encoded = encode_runs_cursor(same_ts, "run_05")
    assert decode_runs_cursor(encoded) == (same_ts, "run_05")

    # Legacy /api/runs endpoint remains a JSON list in deterministic order
    legacy = client.get("/api/runs", params={"limit": 5})
    assert legacy.status_code == 200
    assert [r["run_id"] for r in legacy.json()] == ["run_10", "run_09", "run_08", "run_06", "run_05"]


def test_history_search_supports_unicode_casefolding_and_nfc_normalization(
    tmp_path: Path, monkeypatch
) -> None:
    client, store = _make_client_and_store(tmp_path, monkeypatch)
    _seed_synthetic_runs(
        store,
        [
            ("run_uni1", "ÉNERGIE Ångström Measurements", "2026-09-01T10:00:00+00:00"),
            ("run_uni2", "Berliner Straße Café Guide", "2026-09-01T09:00:00+00:00"),
            ("run_uni3", "Unrelated ASCII Topic", "2026-09-01T08:00:00+00:00"),
        ],
    )

    for query in (
        "ÉNERGIE",
        "énergie",
        "e\u0301nergie",  # NFD decomposed e + combining acute accent
        "Ångström",
        "ångström",
        "ÅNGSTRÖM",
    ):
        res = client.get("/api/history", params={"q": query})
        assert res.status_code == 200, query
        body = res.json()
        assert body["total_count"] == 3, query
        assert body["matching_count"] == 1, query
        assert [item["run_id"] for item in body["items"]] == ["run_uni1"], query

    for query in ("straße", "STRASSE", "café", "CAFÉ"):
        res = client.get("/api/history", params={"q": query})
        assert res.status_code == 200, query
        body = res.json()
        assert body["matching_count"] == 1, query
        assert [item["run_id"] for item in body["items"]] == ["run_uni2"], query


def test_history_page_counts_and_items_share_single_deferred_read_snapshot(
    tmp_path: Path, monkeypatch
) -> None:
    from contextlib import contextmanager

    _, store = _make_client_and_store(tmp_path, monkeypatch)
    _seed_synthetic_runs(
        store,
        [("run_snap1", "Snapshot Battery Study 1", "2026-09-10T10:00:00+00:00")],
    )

    original_connect = store.db.connect
    writer_ran = False
    select_seen = 0

    @contextmanager
    def _traced_connect(*args, **kwargs):
        with original_connect(*args, **kwargs) as conn:
            def _trace(sql: str) -> None:
                nonlocal writer_ran, select_seen
                if sql.lstrip().upper().startswith("SELECT"):
                    select_seen += 1
                    # SQLite invokes trace BEFORE executing each statement, so select_seen == 2
                    # fires strictly AFTER SELECT #1 has acquired the deferred WAL read snapshot
                    # and BEFORE SELECT #2 executes.
                    if select_seen == 2 and not writer_ran:
                        writer_ran = True
                        report = ResearchReport(
                            run_id="run_snap2",
                            topic="Snapshot Battery Study 2",
                            depth="standard",
                            created_at="2026-09-10T11:00:00+00:00",
                            executive_summary="Summary 2",
                            overall_consensus=0.85,
                        )
                        with original_connect(immediate=True) as writer_conn:
                            writer_conn.execute(
                                """
                                INSERT INTO research_runs (
                                    run_id, topic, depth, created_at, overall_consensus,
                                    sources_count, conflicts_count, report_json
                                )
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    "run_snap2",
                                    "Snapshot Battery Study 2",
                                    "standard",
                                    "2026-09-10T11:00:00+00:00",
                                    0.85,
                                    2,
                                    0,
                                    report.model_dump_json(),
                                ),
                            )

            conn.set_trace_callback(_trace)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    monkeypatch.setattr(store.db, "connect", _traced_connect)
    page = store.list_runs_page(limit=25, query="Snapshot Battery")

    assert writer_ran is True
    assert select_seen >= 3
    # All three SELECTs saw the exact same pre-insert snapshot (never total=1, matching=2, items=2)
    assert page["total_count"] == 1
    assert page["matching_count"] == 1
    assert [item["run_id"] for item in page["items"]] == ["run_snap1"]

    # After the read transaction ends, a fresh query sees both rows consistently
    monkeypatch.setattr(store.db, "connect", original_connect)
    after = store.list_runs_page(limit=25, query="Snapshot Battery")
    assert after["total_count"] == 2
    assert after["matching_count"] == 2
    assert [item["run_id"] for item in after["items"]] == ["run_snap2", "run_snap1"]
