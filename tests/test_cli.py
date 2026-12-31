"""Offline regression checks for CLI input boundaries and untrusted Rich content."""

from __future__ import annotations

from importlib import import_module
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

from rich.console import Console
from typer.testing import CliRunner
import pytest

from evidentia.api.demo_data import build_demo_report
from evidentia.models.events import ProgressEvent

cli = import_module("evidentia.cli.app")


@pytest.mark.parametrize("args", [
    ["research", ""],
    ["research", "   "],
    ["research", "ab"],
    ["research", "x" * 501],
    ["research", ("word " * 40) + ("   \n  " * 94)],  # 764 chars raw (~200 non-ws) must NOT be silently truncated
    ["research", "test topic", "--depth", "invalid"],
    ["eval", "--depth", "deep"],
    ["eval", "--limit", "0"],
    ["eval", "--limit", "-1"],
    ["eval", "--limit", "11"],
    ["runs", "--limit", "0"],
    ["runs", "--limit", "-1"],
    ["runs", "--limit", "201"],
    ["inspect", "   "],
    ["inspect", "../etc/passwd"],
])
def test_cli_rejects_invalid_options_before_settings_or_providers(monkeypatch, args) -> None:
    def never_settings():
        raise AssertionError("Invalid CLI input must be rejected before initialization")

    monkeypatch.setattr(cli, "get_settings", never_settings)
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 2, (args, result.output, result.exception)


def test_rich_report_renders_untrusted_text_literally(monkeypatch) -> None:
    output = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=140, color_system=None))
    report = build_demo_report()
    report.topic = "Research [/red] topic"
    report.sections[0].heading = "Heading [/blue]"
    report.sources[0].title = "Source [/green]"
    report.evidence_graph.conflicts[0].explanation = "Analysis [/yellow]"
    cli._render_report_to_console(report)
    rendered = output.getvalue()
    for text in (report.topic, report.sections[0].heading, report.sources[0].title,
                 report.evidence_graph.conflicts[0].explanation):
        assert text in rendered


def test_research_progress_and_report_does_not_parse_markup(monkeypatch) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: SimpleNamespace(
        configured_llm_providers=lambda: ["mock"],
    ))

    class FakePipeline:
        async def run(self, topic, *, depth, use_cache, enable_skeptic, on_progress):
            on_progress(ProgressEvent(
                run_id="run_fake001", event_type="stage_start", stage="planner",
                message="Progress [/red] update",
            ))
            return build_demo_report()

    monkeypatch.setattr(cli.ResearchPipeline, "from_settings", lambda _settings: FakePipeline())
    result = CliRunner().invoke(cli.app, ["research", "test topic"])
    assert result.exit_code == 0, result.exception
    assert "Progress [/red] update" in result.output


@pytest.mark.parametrize("args", [
    ["serve", "--host", "0.0.0.0"],
    ["serve", "--host", "::"],
    ["serve", "--host", "192.168.1.10"],
    ["serve", "--host", "example.com"],
    ["serve", "--host", "testserver"],
    ["serve", "--host", "[127.0.0.1]"],
    ["serve", "--host", ""],
    ["serve", "--port", "0"],
    ["serve", "--port", "65536"],
])
def test_cli_serve_rejects_non_local_bind_and_invalid_ports(monkeypatch, args) -> None:
    import uvicorn

    def never_run(*_a, **_kw):
        raise AssertionError("uvicorn.run must not be invoked for disallowed bind arguments")

    monkeypatch.setattr(uvicorn, "run", never_run)
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 2, (args, result.output, result.exception)


@pytest.mark.parametrize(
    ("raw_host", "expected_host", "expected_url"),
    [
        ("127.0.0.1", "127.0.0.1", "http://127.0.0.1:8000"),
        ("localhost", "localhost", "http://localhost:8000"),
        ("::1", "::1", "http://[::1]:8000"),
        ("[::1]", "::1", "http://[::1]:8000"),
    ],
)
def test_cli_serve_accepts_local_loopback_hosts(monkeypatch, raw_host: str, expected_host: str, expected_url: str) -> None:
    import uvicorn

    captured: list[tuple[str, str, int, bool]] = []

    def fake_run(app_path: str, *, host: str, port: int, reload: bool) -> None:
        captured.append((app_path, host, port, reload))

    monkeypatch.setattr(uvicorn, "run", fake_run)
    result = CliRunner().invoke(cli.app, ["serve", "--host", raw_host, "--port", "8000"])
    assert result.exit_code == 0, (raw_host, result.output, result.exception)
    assert captured == [("evidentia.api.server:app", expected_host, 8000, False)]
    assert expected_url in result.output


@pytest.mark.parametrize(
    ("cap", "expected_summary"),
    [
        (14, "quick <= 5, standard <= 10, deep <= 14"),
        (10, "quick <= 5, standard <= 10, deep <= 10"),
        (2, "quick <= 2, standard <= 2, deep <= 2"),
        (20, "quick <= 5, standard <= 10, deep <= 20"),
    ],
)
def test_cli_doctor_and_research_display_effective_depth_budgets(
    tmp_path: Path, monkeypatch, cap: int, expected_summary: str
) -> None:
    from evidentia.config import Settings

    settings = Settings(
        evidentia_db_path=str(tmp_path / f"cli_{cap}.db"),
        evidentia_max_sources=cap,
        gemini_api_key="dummy-key",
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    output = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=160, color_system=None))
    doctor_res = CliRunner().invoke(cli.app, ["doctor"])
    assert doctor_res.exit_code == 0, doctor_res.exception
    assert f"max {cap}" in output.getvalue()
    assert expected_summary in output.getvalue()

    class FakePipeline:
        async def run(self, topic, *, depth, use_cache, enable_skeptic, on_progress):
            return build_demo_report()

    monkeypatch.setattr(cli.ResearchPipeline, "from_settings", lambda _s: FakePipeline())
    output.truncate(0)
    output.seek(0)
    res = CliRunner().invoke(cli.app, ["research", "test topic", "--depth", "deep"])
    assert res.exit_code == 0, res.exception
    assert f"Depth: deep (up to {cap} sources; cap {cap})" in output.getvalue()


def test_cli_research_failure_exits_nonzero_with_redacted_typed_error_and_no_traceback(
    tmp_path: Path, monkeypatch
) -> None:
    from evidentia.config import Settings
    from evidentia.llm.base import LLMProviderError

    custom_secret = "custom-synthetic-provider-secret-987654321"
    pattern_secret = "AIzaSyFakeSyntheticKey1234567890abcd"
    bearer_secret = "Bearer synthetic-bearer-token-value"
    settings = Settings(
        _env_file=None,
        evidentia_db_path=str(tmp_path / "research_fail.db"),
        gemini_api_key=custom_secret,
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    output = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=160, color_system=None))

    class FailingPipeline:
        async def run(self, topic, *, depth, use_cache, enable_skeptic, on_progress):
            raise LLMProviderError(
                "gemini",
                f"Upstream 401 for {custom_secret} and {pattern_secret} ({bearer_secret}) [/red]",
                retryable=False,
            )

    monkeypatch.setattr(cli.ResearchPipeline, "from_settings", lambda _s: FailingPipeline())
    res = CliRunner().invoke(cli.app, ["research", "solid state batteries"])

    assert res.exit_code == 1
    assert isinstance(res.exception, SystemExit) and res.exception.code == 1
    rendered = output.getvalue()
    assert "Research Failed" in rendered
    assert "Provider Error (gemini)" in rendered
    assert "Traceback" not in rendered
    assert "Traceback" not in res.output
    for secret in (custom_secret, pattern_secret, "synthetic-bearer-token-value"):
        assert secret not in rendered
        assert secret not in res.output
    assert "[/red]" in rendered


def test_cli_eval_failure_exits_nonzero_without_secrets_or_traceback(
    tmp_path: Path, monkeypatch
) -> None:
    from evidentia.config import Settings
    from evidentia.llm.base import LLMProviderError

    custom_secret = "groq-synthetic-eval-secret-xyz987654"
    settings = Settings(
        _env_file=None,
        evidentia_db_path=str(tmp_path / "eval_fail.db"),
        groq_api_key=custom_secret,
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    output = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=160, color_system=None))
    monkeypatch.setattr(cli.ResearchPipeline, "from_settings", lambda _s: object())

    async def failing_eval(_pipeline, *, limit, depth, use_cache):
        raise LLMProviderError("groq", f"Quota exceeded with key {custom_secret}", retryable=True)

    monkeypatch.setattr(cli, "run_eval_suite", failing_eval)
    res = CliRunner().invoke(cli.app, ["eval", "--limit", "2", "--depth", "quick"])

    assert res.exit_code == 1
    assert isinstance(res.exception, SystemExit) and res.exception.code == 1
    rendered = output.getvalue()
    assert "Evaluation Failed" in rendered
    assert "Provider Error (groq)" in rendered
    assert "Traceback" not in rendered
    assert "Traceback" not in res.output
    assert custom_secret not in rendered
    assert custom_secret not in res.output


async def test_direct_eval_runner_rejects_unsupported_deep_depth_and_bad_limits_without_work(
    tmp_path: Path,
) -> None:
    from evidentia.evals.runner import run_eval_suite

    class NeverCalledPipeline:
        async def run(self, *_a, **_kw):
            raise AssertionError("pipeline.run must never be invoked for invalid eval parameters")

    for kwargs in (
        {"limit": 1, "depth": "deep"},
        {"limit": 0, "depth": "quick"},
        {"limit": 11, "depth": "quick"},
        {"limit": True, "depth": "quick"},
    ):
        with pytest.raises(ValueError):
            await run_eval_suite(NeverCalledPipeline(), **kwargs)  # type: ignore[arg-type]


def test_cli_inspect_displays_verification_note_safely_without_markup_or_ansi_injection(
    tmp_path: Path, monkeypatch
) -> None:
    from evidentia.config import Settings
    from evidentia.storage.database import Database
    from evidentia.storage.trace_store import TraceStore

    db_path = tmp_path / "inspect_notes.db"
    db = Database(db_path)
    store = TraceStore(db)
    report = build_demo_report()
    report.run_id = "run_inspect_note_1"
    report.evidence_graph.claims[0].quote_verified = False
    report.evidence_graph.claims[0].verification_note = (
        "Numeric boundary mismatch [/yellow][bold red]400[/bold red] vs \x1b[31m500\x1b[0m"
    )
    if len(report.evidence_graph.claims) > 1:
        report.evidence_graph.claims[1].quote_verified = True
        report.evidence_graph.claims[1].receipt_source = "excerpt"
        report.evidence_graph.claims[1].verification_note = ""
    store.save_report(report)

    settings = Settings(_env_file=None, evidentia_db_path=str(db_path))
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    output = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=180, color_system=None))
    res = CliRunner().invoke(cli.app, ["inspect", "run_inspect_note_1"])

    assert res.exit_code == 0, res.exception
    rendered = output.getvalue()
    assert "Verification note:" in rendered
    assert "Numeric boundary mismatch [/yellow][bold red]400[/bold red] vs 500" in rendered
    assert "\x1b" not in rendered
    assert "[31m" not in rendered
    if len(report.evidence_graph.claims) > 1:
        assert "Receipt source: excerpt only" in rendered


def test_cli_doctor_reports_corrupt_directory_symlink_and_invalid_parent_db_unavailable(
    tmp_path: Path, monkeypatch
) -> None:
    from evidentia.config import Settings

    # 1. Corrupt non-SQLite file must be UNAVAILABLE (not READY) and remain unmodified
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_payload = b"not a valid sqlite database header!"
    corrupt_db.write_bytes(corrupt_payload)
    corrupt_db.chmod(0o600)

    # 2. Directory passed as DB path
    dir_db = tmp_path / "db_as_dir"
    dir_db.mkdir()

    # 3. Symlink passed as DB path
    real_target = tmp_path / "real_target.db"
    real_target.write_bytes(b"")
    real_target.chmod(0o600)
    symlink_db = tmp_path / "link.db"
    symlink_db.symlink_to(real_target)

    # 4. Parent path is a regular file
    blocker_file = tmp_path / "not_a_dir"
    blocker_file.write_text("blocker", encoding="utf-8")
    blocked_db = blocker_file / "evidentia.db"

    for bad_path in (corrupt_db, dir_db, symlink_db, blocked_db):
        settings = Settings(_env_file=None, evidentia_db_path=str(bad_path), gemini_api_key="dummy-key")
        monkeypatch.setattr(cli, "get_settings", lambda s=settings: s)
        output = StringIO()
        monkeypatch.setattr(cli, "console", Console(file=output, width=160, color_system=None))
        res = CliRunner().invoke(cli.app, ["doctor"])

        assert res.exit_code == 1, (bad_path, output.getvalue())
        assert isinstance(res.exception, SystemExit) and res.exception.code == 1
        rendered = output.getvalue()
        assert "UNAVAILABLE" in rendered
        assert "Storage Check Failed" in rendered
        assert "Traceback" not in rendered
        sqlite_lines = [line for line in rendered.splitlines() if "SQLite Cache & Trace Store" in line]
        assert sqlite_lines and "READY" not in sqlite_lines[0]

    # Corrupt file was never overwritten by doctor
    assert corrupt_db.read_bytes() == corrupt_payload


def test_cli_doctor_preserves_saved_reports_on_healthy_existing_db(
    tmp_path: Path, monkeypatch
) -> None:
    from evidentia.config import Settings
    from evidentia.storage.database import Database
    from evidentia.storage.trace_store import TraceStore

    db_path = tmp_path / "healthy_existing.db"
    store = TraceStore(Database(db_path))
    demo = build_demo_report()
    demo.run_id = "run_preserve_001"
    store.save_report(demo)

    settings = Settings(_env_file=None, evidentia_db_path=str(db_path), gemini_api_key="dummy-key")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    output = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=160, color_system=None))
    res = CliRunner().invoke(cli.app, ["doctor"])

    assert res.exit_code == 0, output.getvalue()
    sqlite_lines = [line for line in output.getvalue().splitlines() if "SQLite Cache & Trace Store" in line]
    assert sqlite_lines and "READY" in sqlite_lines[0]
    reloaded = store.get_report("run_preserve_001")
    assert reloaded is not None and reloaded.topic == demo.topic


@pytest.mark.parametrize(
    "args",
    [
        ["--help"],
        ["doctor", "--help"],
        ["research", "--help"],
        ["eval", "--help"],
        ["inspect", "--help"],
        ["runs", "--help"],
        ["serve", "--help"],
        ["cache", "--help"],
    ],
)
def test_cli_help_commands_succeed_offline(args: list[str]) -> None:
    res = CliRunner().invoke(cli.app, args)
    assert res.exit_code == 0, (args, res.output, res.exception)


def test_cli_research_preserves_multiline_topic_and_indentation_verbatim(
    tmp_path: Path, monkeypatch
) -> None:
    from evidentia.config import Settings

    multiline_topic = (
        "Compare GIL behavior in:\n"
        "    def worker(items):\n"
        "        return [x * 2 for x in items]\n"
        "across Python 3.12 and 3.13?"
    )
    assert 3 <= len(multiline_topic) <= 500
    settings = Settings(
        _env_file=None,
        evidentia_db_path=str(tmp_path / "multiline_topic.db"),
        gemini_api_key="dummy-key",
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    captured_topics: list[str] = []

    class CapturingPipeline:
        async def run(self, topic, *, depth, use_cache, enable_skeptic, on_progress):
            captured_topics.append(topic)
            return build_demo_report()

    monkeypatch.setattr(cli.ResearchPipeline, "from_settings", lambda _s: CapturingPipeline())
    output = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=160, color_system=None))
    res = CliRunner().invoke(cli.app, ["research", multiline_topic])
    assert res.exit_code == 0, res.exception
    assert captured_topics == [multiline_topic]


def test_cli_doctor_rejects_in_memory_and_incompatible_schema_without_modifying_file(
    tmp_path: Path, monkeypatch
) -> None:
    import sqlite3
    from evidentia.config import Settings

    # 1. :memory: cannot persist across separate CLI invocations -> UNAVAILABLE, exit 1
    for mem_path in (":memory:", "file::memory:?cache=shared"):
        settings = Settings(_env_file=None, evidentia_db_path=mem_path, gemini_api_key="dummy-key")
        monkeypatch.setattr(cli, "get_settings", lambda s=settings: s)
        output = StringIO()
        monkeypatch.setattr(cli, "console", Console(file=output, width=160, color_system=None))
        res = CliRunner().invoke(cli.app, ["doctor"])
        assert res.exit_code == 1, (mem_path, output.getvalue())
        rendered = output.getvalue()
        sqlite_lines = [line for line in rendered.splitlines() if "SQLite Cache & Trace Store" in line]
        assert sqlite_lines and "UNAVAILABLE" in sqlite_lines[0] and "READY" not in sqlite_lines[0]

    # 2. Legacy/incomplete SQLite DB missing required columns & tables -> UNAVAILABLE without mutating schema/data
    legacy_db = tmp_path / "legacy_incomplete.db"
    conn = sqlite3.connect(legacy_db)
    try:
        conn.execute("CREATE TABLE research_runs (run_id TEXT PRIMARY KEY, topic TEXT NOT NULL);")
        conn.execute("INSERT INTO research_runs (run_id, topic) VALUES ('legacy_1', 'Saved legacy row');")
        conn.commit()
    finally:
        conn.close()
    legacy_db.chmod(0o600)

    settings = Settings(_env_file=None, evidentia_db_path=str(legacy_db), gemini_api_key="dummy-key")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    output = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=180, color_system=None))
    res = CliRunner().invoke(cli.app, ["doctor"])

    assert res.exit_code == 1, output.getvalue()
    rendered = output.getvalue()
    sqlite_lines = [line for line in rendered.splitlines() if "SQLite Cache & Trace Store" in line]
    assert sqlite_lines and "UNAVAILABLE" in sqlite_lines[0] and "READY" not in sqlite_lines[0]
    assert "Incompatible SQLite schema" in rendered

    # Verify doctor did NOT alter or migrate the legacy database tables or rows
    check_conn = sqlite3.connect(legacy_db)
    try:
        tables = {
            row[0]
            for row in check_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        }
        rows = check_conn.execute("SELECT run_id, topic FROM research_runs;").fetchall()
    finally:
        check_conn.close()
    assert tables == {"research_runs"}
    assert rows == [("legacy_1", "Saved legacy row")]


def test_cli_inspect_preserves_full_long_statement_and_verification_note_and_excerpt_label(
    tmp_path: Path, monkeypatch
) -> None:
    from evidentia.config import Settings
    from evidentia.storage.database import Database
    from evidentia.storage.trace_store import TraceStore

    db_path = tmp_path / "inspect_long_notes.db"
    store = TraceStore(Database(db_path))
    report = build_demo_report()
    report.run_id = "run_inspect_long_1"

    statement_tail = "FINAL_CLAIM_CONCLUSION_TOKEN_520"
    long_statement = ("Solid-state electrolyte pilot measurements remained consistent across thermal cycles. " * 6) + statement_tail
    assert len(long_statement) > 520

    note_tail = "FINAL_VERIFICATION_NOTE_TAIL_339"
    long_note = ("Quote verification flagged an ungrounded percentage delta between the abstract and table. " * 4) + note_tail
    assert len(long_note) > 339

    report.evidence_graph.claims[0].statement = long_statement
    report.evidence_graph.claims[0].quote_verified = True
    report.evidence_graph.claims[0].receipt_source = "excerpt"
    report.evidence_graph.claims[0].verification_note = long_note
    store.save_report(report)

    settings = Settings(_env_file=None, evidentia_db_path=str(db_path))
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    output = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=180, color_system=None))
    res = CliRunner().invoke(cli.app, ["inspect", "run_inspect_long_1"])

    assert res.exit_code == 0, res.exception
    rendered = output.getvalue()
    # Normalize table line wrapping when verifying complete tail tokens
    flattened = " ".join(rendered.split())
    assert statement_tail in flattened
    assert note_tail in flattened
    assert "Receipt source: excerpt only" in flattened


def test_cli_inspect_discloses_new_and_legacy_demo_fixtures_without_mutating_sqlite(
    tmp_path: Path, monkeypatch
) -> None:
    from evidentia.config import Settings
    from evidentia.engine.synthesizer import render_report_markdown
    from evidentia.storage.database import Database
    from evidentia.storage.trace_store import TraceStore

    db_path = tmp_path / "demo_provenance.db"
    store = TraceStore(Database(db_path))

    # 1. New versioned demo report
    new_demo = build_demo_report()
    store.save_report(new_demo)

    # 2. Legacy pre-M3-11 demo report stored without fixture fields or disclosure in markdown
    legacy_demo = build_demo_report().model_copy(
        update={
            "run_id": "demo_legacy_stored",
            "is_demo_fixture": False,
            "fixture_version": None,
            "fixture_as_of_date": None,
            "fixture_notice": None,
            "markdown": "# Legacy Demo\n\nBody without disclosure.\n",
        }
    )
    store.save_report(legacy_demo)

    settings = Settings(_env_file=None, evidentia_db_path=str(db_path))
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    # Inspect new demo
    out_new = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out_new, width=160, color_system=None))
    res_new = CliRunner().invoke(cli.app, ["inspect", new_demo.run_id])
    assert res_new.exit_code == 0, res_new.exception
    rendered_new = out_new.getvalue()
    assert "SYNTHETIC EXAMPLE FIXTURE" in rendered_new
    assert "demo.2026.06.v1" in rendered_new
    assert "2026-06-20" in rendered_new

    # Inspect legacy demo: labeled legacy synthetic without fabricating version/date or mutating SQLite
    out_legacy = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=out_legacy, width=160, color_system=None))
    res_legacy = CliRunner().invoke(cli.app, ["inspect", "demo_legacy_stored"])
    assert res_legacy.exit_code == 0, res_legacy.exception
    rendered_legacy = out_legacy.getvalue()
    assert "LEGACY SYNTHETIC EXAMPLE FIXTURE" in rendered_legacy
    assert "demo.2026.06.v1" not in rendered_legacy
    assert "2026-06-20" not in rendered_legacy

    # Re-rendering legacy demo Markdown emits legacy disclosure without fabricating version/date
    re_md = render_report_markdown(legacy_demo)
    assert "> **Example Fixture (legacy):**" in re_md
    assert "demo.2026.06.v1" not in re_md

    # Stored SQLite record remained untouched
    reloaded = store.get_report("demo_legacy_stored")
    assert reloaded is not None
    assert reloaded.is_demo_fixture is False
    assert reloaded.fixture_version is None
    assert reloaded.markdown == "# Legacy Demo\n\nBody without disclosure.\n"


def test_cli_eval_scorecard_displays_evaluated_benchmark_version_and_partial_subset(
    tmp_path: Path, monkeypatch
) -> None:
    from evidentia.config import Settings
    from evidentia.models.schemas import CaseEvalResult, DeterministicEvalMetrics, EvalSuiteReport

    settings = Settings(
        _env_file=None,
        evidentia_db_path=str(tmp_path / "eval_scorecard.db"),
        gemini_api_key="dummy-key",
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli.ResearchPipeline, "from_settings", lambda _s: object())

    async def fake_eval_suite(_pipeline, *, limit, depth, use_cache):
        return EvalSuiteReport(
            eval_id="eval_ver01",
            suite_name="mixed",
            benchmark_suite_version="v1",
            benchmark_as_of_date="2026-05-01",
            fixture_suite_version="suite.v2",
            fixture_total_cases=2,
            average_composite_score=91.0,
            average_fact_recall=1.0,
            average_citation_integrity=1.0,
            contradiction_accuracy=1.0,
            results=[
                CaseEvalResult(
                    case_id="case_v1",
                    question="Question 1?",
                    run_id="run_eval_1",
                    deterministic=DeterministicEvalMetrics(
                        citation_integrity_rate=1.0,
                        section_source_coverage=1.0,
                        quote_verification_rate=1.0,
                    ),
                    fact_recall=1.0,
                    myth_avoidance=1.0,
                    contradiction_match=True,
                    composite_score=91.0,
                    benchmark_version="v1",
                    as_of_date="2026-05-01",
                )
            ],
        )

    monkeypatch.setattr(cli, "run_eval_suite", fake_eval_suite)
    output = StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=180, color_system=None))
    res = CliRunner().invoke(cli.app, ["eval", "--limit", "1", "--depth", "quick"])

    assert res.exit_code == 0, res.exception
    rendered = output.getvalue()
    assert "Benchmark: v1 (as of 2026-05-01)" in rendered
    assert "1/2 cases" in rendered
    assert "fixture: suite.v2" in rendered
    assert "v1 (2026-05-01)" in rendered
