"""Persistence for Research Runs, Auditable Step Traces, and Evaluation Benchmarks."""

from __future__ import annotations

import base64
from collections.abc import Callable
import json
from typing import Any
import unicodedata

from evidentia.models.schemas import EvalSuiteReport, ResearchReport, ResearchStep
from evidentia.storage.database import Database

_MAX_HISTORY_CURSOR_LEN = 512


def _normalize_search_text(text: str) -> str:
    """Normalize text with Unicode NFC + casefold for consistent case-insensitive matching."""
    return unicodedata.normalize("NFC", text).casefold()


def _unicode_contains(haystack: str | None, normalized_needle: str | None) -> int:
    """SQLite scalar predicate for literal Unicode case-insensitive substring matching."""
    if not haystack or not normalized_needle:
        return 0
    return 1 if normalized_needle in _normalize_search_text(haystack) else 0


def encode_runs_cursor(created_at: str, run_id: str) -> str:
    """Encode a deterministic `(created_at, run_id)` keyset cursor as URL-safe base64."""
    raw = json.dumps({"c": created_at, "id": run_id}, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_runs_cursor(cursor: str) -> tuple[str, str]:
    """Decode and strictly validate an opaque keyset pagination cursor."""
    if not isinstance(cursor, str) or not cursor or len(cursor) > _MAX_HISTORY_CURSOR_LEN:
        raise ValueError("Invalid pagination cursor")
    if not all(ch.isalnum() or ch in "-_" for ch in cursor):
        raise ValueError("Invalid pagination cursor")
    padded = cursor + "=" * ((4 - len(cursor) % 4) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        payload = json.loads(decoded)
    except Exception as exc:
        raise ValueError("Invalid pagination cursor") from exc
    if (
        not isinstance(payload, dict)
        or set(payload.keys()) != {"c", "id"}
        or not isinstance(payload["c"], str)
        or not isinstance(payload["id"], str)
        or not payload["c"].strip()
        or not payload["id"].strip()
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in payload["c"] + payload["id"])
    ):
        raise ValueError("Invalid pagination cursor")
    return payload["c"], payload["id"]


class TraceStore:
    """Saves and retrieves complete research runs, step traces, and eval scorecards."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def save_report(
        self,
        report: ResearchReport,
        *,
        commit_gate: Callable[[Callable[[], None]], bool] | None = None,
    ) -> bool:
        """Persist a report and its steps atomically, optionally synchronized via `commit_gate`.

        When `commit_gate` is provided, it wraps the final SQLite `COMMIT` statement so
        cancellation and commit linearize cleanly: if `commit_gate` returns False, the
        transaction rolls back and no report or step rows become visible.
        """
        with self.db.connect(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO research_runs (
                    run_id, topic, depth, created_at, overall_consensus,
                    sources_count, conflicts_count, report_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    topic = excluded.topic,
                    depth = excluded.depth,
                    created_at = excluded.created_at,
                    overall_consensus = excluded.overall_consensus,
                    sources_count = excluded.sources_count,
                    conflicts_count = excluded.conflicts_count,
                    report_json = excluded.report_json
                """,
                (
                    report.run_id,
                    report.topic,
                    report.depth,
                    report.created_at,
                    report.overall_consensus,
                    len(report.sources),
                    len(report.evidence_graph.conflicts),
                    report.model_dump_json(),
                ),
            )
            conn.execute("DELETE FROM research_steps WHERE run_id = ?", (report.run_id,))
            for step in report.steps:
                conn.execute(
                    """
                    INSERT INTO research_steps (
                        run_id, step_index, timestamp, stage, action, input_summary,
                        output_summary, provider, cache_hit, duration_ms, metadata_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report.run_id,
                        step.step_index,
                        step.timestamp,
                        step.stage,
                        step.action,
                        step.input_summary,
                        step.output_summary,
                        step.provider,
                        1 if step.cache_hit else 0,
                        step.duration_ms,
                        json.dumps(step.metadata),
                    ),
                )

            if commit_gate is not None:
                def _commit_tx() -> None:
                    if conn.in_transaction:
                        conn.execute("COMMIT;")

                if not commit_gate(_commit_tx):
                    if conn.in_transaction:
                        conn.execute("ROLLBACK;")
                    return False
                return True
        return True

    def get_report(self, run_id: str) -> ResearchReport | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM research_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return ResearchReport.model_validate_json(row["report_json"])

    def list_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, topic, depth, created_at, overall_consensus,
                       sources_count, conflicts_count
                FROM research_runs
                ORDER BY created_at DESC, run_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_runs_page(
        self,
        *,
        limit: int = 25,
        query: str = "",
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """Return a stable, keyset-paginated and optionally filtered slice of saved runs.

        Orders strictly by `(created_at DESC, run_id DESC)` so equal timestamps never reorder,
        duplicate, or skip rows across pages.
        """
        if limit < 1 or limit > 200:
            raise ValueError("limit must be between 1 and 200")
        normalized_query = query.strip()
        cursor_pair = decode_runs_cursor(cursor) if cursor is not None and cursor != "" else None

        where_clauses: list[str] = []
        params: list[Any] = []
        if normalized_query:
            where_clauses.append("unicode_contains(topic, ?) = 1")
            params.append(_normalize_search_text(normalized_query))

        count_where = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        count_params = list(params)

        if cursor_pair is not None:
            c_created_at, c_run_id = cursor_pair
            where_clauses.append("(created_at < ? OR (created_at = ? AND run_id < ?))")
            params.extend([c_created_at, c_created_at, c_run_id])

        page_where = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        page_params = [*params, limit + 1]

        with self.db.connect(read_transaction=True) as conn:
            if normalized_query:
                conn.create_function("unicode_contains", 2, _unicode_contains, deterministic=True)
            total_count = int(
                conn.execute("SELECT COUNT(*) AS n FROM research_runs").fetchone()["n"]
            )
            if normalized_query:
                matching_count = int(
                    conn.execute(
                        f"SELECT COUNT(*) AS n FROM research_runs {count_where}",
                        count_params,
                    ).fetchone()["n"]
                )
            else:
                matching_count = total_count

            rows = conn.execute(
                f"""
                SELECT run_id, topic, depth, created_at, overall_consensus,
                       sources_count, conflicts_count
                FROM research_runs
                {page_where}
                ORDER BY created_at DESC, run_id DESC
                LIMIT ?
                """,
                page_params,
            ).fetchall()

        has_more = len(rows) > limit
        items = [dict(r) for r in rows[:limit]]
        next_cursor = (
            encode_runs_cursor(items[-1]["created_at"], items[-1]["run_id"])
            if has_more and items
            else None
        )
        return {
            "items": items,
            "next_cursor": next_cursor,
            "has_more": has_more,
            "total_count": total_count,
            "matching_count": matching_count,
            "limit": limit,
            "query": normalized_query,
        }

    def count_runs(self) -> int:
        with self.db.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM research_runs").fetchone()
        return int(row["n"])

    def delete_run(self, run_id: str) -> bool:
        """Delete a saved run and its step traces. Returns True if a run was removed."""
        with self.db.connect() as conn:
            conn.execute("DELETE FROM research_steps WHERE run_id = ?", (run_id,))
            deleted = conn.execute("DELETE FROM research_runs WHERE run_id = ?", (run_id,)).rowcount
        return deleted > 0

    def get_steps(self, run_id: str) -> list[ResearchStep]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT step_index, timestamp, stage, action, input_summary, output_summary,
                       provider, cache_hit, duration_ms, metadata_json
                FROM research_steps
                WHERE run_id = ?
                ORDER BY step_index ASC
                """,
                (run_id,),
            ).fetchall()
        return [
            ResearchStep(
                step_index=r["step_index"],
                timestamp=r["timestamp"],
                stage=r["stage"],
                action=r["action"],
                input_summary=r["input_summary"],
                output_summary=r["output_summary"],
                provider=r["provider"],
                cache_hit=bool(r["cache_hit"]),
                duration_ms=r["duration_ms"],
                metadata=json.loads(r["metadata_json"] or "{}"),
            )
            for r in rows
        ]

    # --- Eval Runs ---

    def save_eval_report(self, eval_report: EvalSuiteReport) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    eval_id, suite_name, created_at, avg_composite,
                    avg_fact_recall, avg_citation_integrity, contradiction_accuracy, eval_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_report.eval_id,
                    eval_report.suite_name,
                    eval_report.created_at,
                    eval_report.average_composite_score,
                    eval_report.average_fact_recall,
                    eval_report.average_citation_integrity,
                    eval_report.contradiction_accuracy,
                    eval_report.model_dump_json(),
                ),
            )

    def list_eval_runs(self, limit: int = 20) -> list[EvalSuiteReport]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT eval_json FROM eval_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [EvalSuiteReport.model_validate_json(r["eval_json"]) for r in rows]
