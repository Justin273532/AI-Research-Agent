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
    ["research", "test topic", "--depth", "invalid"],
    ["eval", "--depth", "deep"],
    ["eval", "--limit", "0"],
    ["eval", "--limit", "-1"],
    ["eval", "--limit", "11"],
    ["runs", "--limit", "-1"],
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
