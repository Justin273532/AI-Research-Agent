"""Persistence for Research Runs, Auditable Step Traces, and Evaluation Benchmarks."""

from __future__ import annotations

from collections.abc import Callable
import json
from typing import Any

from evidentia.models.schemas import EvalSuiteReport, ResearchReport, ResearchStep
from evidentia.storage.database import Database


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
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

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
