"""EVIDENTIA CLI — Sleek Rich + Typer terminal workbench for adversarial AI research."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import re
import sqlite3
import stat
from typing import Any, Optional

from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
import typer

from evidentia.config import get_settings
from evidentia.engine.pipeline import ResearchPipeline
from evidentia.engine.synthesizer import get_demo_fixture_disclosure
from evidentia.evals.runner import (
    MAX_EVAL_LIMIT,
    MIN_EVAL_LIMIT,
    VALID_EVAL_DEPTHS,
    load_benchmarks,
    run_eval_suite,
)
from evidentia.llm.base import LLMProviderError
from evidentia.models.events import ProgressEvent
from evidentia.models.schemas import AtomicClaim, ResearchReport
from evidentia.security import (
    is_valid_identifier,
    normalize_local_bind_host,
    redact_secrets,
    reject_symlink_path,
    sanitize_untrusted_text,
)
from evidentia.storage.cache import ResearchCache
from evidentia.storage.database import Database, validate_database_schema
from evidentia.storage.trace_store import TraceStore

app = typer.Typer(
    name="evidentia",
    help="EVIDENTIA — $0 Adversarial Evidence-Graph AI Research Engine (CLI + GUI)",
    no_args_is_help=True,
)
cache_app = typer.Typer(help="Inspect or clear the SQLite query/page cache.")
app.add_typer(cache_app, name="cache")

console = Console()

def _validate_research_topic(value: str) -> str:
    # Match API ResearchRequest bounds without silent truncation and preserve meaningful whitespace/newlines.
    raw = value or ""
    without_ansi = _ANSI_ESCAPE_RE.sub("", raw)
    cleaned = sanitize_untrusted_text(without_ansi, max_chars=len(without_ansi)).strip()
    if len(cleaned) < 3:
        raise typer.BadParameter("Research topic must be at least 3 characters.")
    if len(raw) > 500 or len(cleaned) > 500:
        raise typer.BadParameter("Research topic must be at most 500 characters.")
    return cleaned


def _validate_research_depth(value: str) -> str:
    if value not in {"quick", "standard", "deep"}:
        raise typer.BadParameter("Depth must be quick, standard or deep.")
    return value


def _validate_eval_depth(value: str) -> str:
    if value not in VALID_EVAL_DEPTHS:
        raise typer.BadParameter("Depth must be quick or standard.")
    return value


def _validate_optional_run_id(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or not is_valid_identifier(cleaned):
        raise typer.BadParameter("Run ID must be 3-64 letters, digits, hyphens, or underscores.")
    return cleaned


def _validate_local_bind_host(value: str) -> str:
    normalized = normalize_local_bind_host(value)
    if normalized is None:
        raise typer.BadParameter(
            "Only local loopback hosts are supported (127.0.0.1, localhost, or ::1)."
        )
    return normalized


def _collect_secret_values(settings: Any) -> list[str]:
    secrets: list[str] = []
    for attr in ("gemini_api_key", "groq_api_key", "openrouter_api_key", "tavily_api_key"):
        val = getattr(settings, attr, "")
        if isinstance(val, str) and val.strip():
            secrets.append(val.strip())
    return secrets


_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")


def _strip_terminal_controls(text: str, *, max_chars: int | None = None) -> str:
    without_ansi = _ANSI_ESCAPE_RE.sub("", text or "")
    limit = len(without_ansi) if max_chars is None else max_chars
    return " ".join(sanitize_untrusted_text(without_ansi, max_chars=limit).split())


def _sanitize_cli_message(message: str, secrets: list[str] | None = None, *, max_chars: int = 500) -> str:
    redacted = redact_secrets(message or "", secrets or [])
    cleaned = _strip_terminal_controls(redacted, max_chars=max_chars)
    return cleaned or "Unexpected error."


def _load_settings_or_fail(command_label: str) -> Any:
    try:
        return get_settings()
    except AssertionError:
        raise
    except Exception as exc:
        _fail_cli(command_label, exc)
        raise AssertionError("unreachable")


def _classify_cli_error(exc: Exception) -> str:
    if isinstance(exc, LLMProviderError):
        provider = (exc.provider or "").strip()
        return f"Provider Error ({provider})" if provider else "Provider Error"
    if isinstance(exc, ValueError):
        return "Invalid Input"
    if isinstance(exc, (PermissionError, OSError, sqlite3.Error)):
        return "Storage / I/O Error"
    return type(exc).__name__


def _fail_cli(command_label: str, exc: Exception, settings: Any = None, *, code: int = 1) -> None:
    secrets = _collect_secret_values(settings) if settings is not None else []
    kind = _classify_cli_error(exc)
    detail = _sanitize_cli_message(str(exc), secrets)
    console.print(
        Panel(
            escape(detail),
            title=f"{escape(command_label)} Failed · {escape(kind)}",
            border_style="red",
        )
    )
    raise typer.Exit(code=code)


def _check_database_readiness(db_path_raw: str | Path, secrets: list[str] | None = None) -> tuple[bool, str, str]:
    """Verify persistent SQLite storage is usable, intact, and schema-compatible without modifying user data.

    Returns `(ready, display_path, note)`.
    """
    raw_str = str(db_path_raw) if db_path_raw is not None else ""
    stripped = raw_str.strip()
    if not stripped:
        return False, "(unset)", "Database path is empty."
    if "\x00" in raw_str:
        return False, _sanitize_cli_message(raw_str, secrets), "Database path contains null byte."
    if stripped == ":memory:" or stripped.lower().startswith("file::memory:"):
        return (
            False,
            stripped,
            "In-memory SQLite database does not persist across separate CLI connections; configure a file path.",
        )

    db_path = Path(raw_str)
    try:
        display_path = str(db_path.resolve())
    except OSError:
        display_path = raw_str

    try:
        # For an existing non-empty file, validate integrity and required schema read-only FIRST
        # so an incomplete/legacy or unrelated SQLite file is never modified during diagnostics.
        existing_stat: os.stat_result | None = None
        try:
            existing_stat = os.lstat(db_path)
        except FileNotFoundError:
            existing_stat = None

        if existing_stat is not None:
            for candidate in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
                reject_symlink_path(candidate, label="SQLite database file")
            if not stat.S_ISREG(existing_stat.st_mode):
                raise PermissionError(f"Refusing to use non-regular file for sensitive local data: {db_path}")
            if existing_stat.st_size > 0:
                ro_conn = sqlite3.connect(db_path, timeout=5.0)
                try:
                    ro_conn.execute("PRAGMA query_only=ON;")
                    qc = ro_conn.execute("PRAGMA quick_check(1);").fetchone()
                    if qc is None or str(qc[0]).lower() != "ok":
                        reason = str(qc[0]) if qc is not None else "integrity check returned no result"
                        return (
                            False,
                            display_path,
                            f"SQLite integrity check failed: {_sanitize_cli_message(reason, secrets)}",
                        )
                    schema_issues = validate_database_schema(ro_conn)
                    if schema_issues:
                        return (
                            False,
                            display_path,
                            f"Incompatible SQLite schema ({'; '.join(schema_issues[:4])})",
                        )
                finally:
                    ro_conn.close()

        db = Database(db_path)
        with db.connect(read_transaction=True) as conn:
            row = conn.execute("PRAGMA quick_check(1);").fetchone()
            if row is None or str(row[0]).lower() != "ok":
                reason = str(row[0]) if row is not None else "integrity check returned no result"
                return False, display_path, f"SQLite integrity check failed: {_sanitize_cli_message(reason, secrets)}"
            schema_issues = validate_database_schema(conn)
            if schema_issues:
                return (
                    False,
                    display_path,
                    f"Incompatible SQLite schema ({'; '.join(schema_issues[:4])})",
                )
    except Exception as exc:
        return False, display_path, _sanitize_cli_message(str(exc), secrets, max_chars=260)

    if db.permission_warnings:
        warn = _sanitize_cli_message(db.permission_warnings[0], secrets, max_chars=180)
        return True, display_path, f"{display_path} (warning: {warn})"
    return True, display_path, display_path


def _format_claim_receipt_cell(claim: AtomicClaim) -> str:
    """Format an atomic claim, verbatim quote, receipt provenance, and verification note intact for Rich."""
    statement = _strip_terminal_controls(claim.statement)
    quote = _strip_terminal_controls(claim.verbatim_quote)
    parts = [escape(statement)]
    if quote:
        parts.append(f'[dim]"{escape(quote)}"[/dim]')
    note = _strip_terminal_controls(redact_secrets(claim.verification_note or ""))
    if note:
        parts.append(f"[yellow]Verification note:[/yellow] {escape(note)}")
    if claim.quote_verified and claim.receipt_source == "excerpt":
        parts.append("[dim]Receipt source: excerpt only[/dim]")
    return "\n".join(parts)


STAGE_STYLE = {
    "planner": "cyan",
    "search": "blue",
    "extract": "magenta",
    "claims": "green",
    "skeptic": "yellow",
    "graph": "bright_red",
    "synthesize": "bright_green",
    "complete": "bold green",
}


def _render_demo_fixture_panel(report: ResearchReport) -> None:
    is_legacy_demo, disclosure = get_demo_fixture_disclosure(report)
    if disclosure is None:
        return
    fixture_text = _strip_terminal_controls(disclosure)
    meta_bits: list[str] = []
    if report.fixture_version:
        meta_bits.append(f"Version: {escape(_strip_terminal_controls(report.fixture_version))}")
    if report.fixture_as_of_date:
        meta_bits.append(f"As of: {escape(_strip_terminal_controls(report.fixture_as_of_date))}")
    body = f"{escape(fixture_text)}\n[dim]{' | '.join(meta_bits)}[/dim]" if meta_bits else escape(fixture_text)
    title = (
        "LEGACY SYNTHETIC EXAMPLE FIXTURE (NOT A LIVE PROVIDER RUN)"
        if is_legacy_demo
        else "SYNTHETIC EXAMPLE FIXTURE (NOT A LIVE PROVIDER RUN)"
    )
    console.print(Panel(body, title=title, border_style="yellow"))


def _render_report_to_console(report: ResearchReport) -> None:
    consensus_pct = int(round(report.overall_consensus * 100))
    consensus_color = "green" if consensus_pct >= 75 else "yellow" if consensus_pct >= 55 else "red"

    header = (
        f"[bold]{escape(report.topic)}[/bold]\n"
        f"Run ID: [cyan]{escape(report.run_id)}[/cyan]  |  "
        f"Consensus: [{consensus_color}]{consensus_pct}%[/{consensus_color}]  |  "
        f"Sources: [bold]{len(report.sources)}[/bold]  |  "
        f"Verified Quotes: [bold]{report.metrics.claims_quote_verified}/{report.metrics.claims_extracted}[/bold]  |  "
        f"Conflicts: [bold]{len(report.evidence_graph.conflicts)}[/bold]\n"
        f"Cache Saved: [green]{report.metrics.search_cache_hits} searches, {report.metrics.page_cache_hits} pages[/green]  |  "
        f"LLM Calls: {report.metrics.llm_calls}  |  Duration: {report.metrics.total_duration_ms / 1000:.1f}s"
    )
    console.print(Panel(header, title="EVIDENTIA RESEARCH DOSSIER", border_style="bright_blue"))
    _render_demo_fixture_panel(report)

    console.print(Panel(Markdown(report.executive_summary), title="Executive Summary", border_style="cyan"))

    source_map = {s.source_id: s for s in report.sources}
    for sec in report.sections:
        sec_pct = int(round(sec.consensus_score * 100))
        badge = "[bold red]CONTESTED[/bold red]" if sec.contested else "[bold green]CONSENSUS[/bold green]"
        console.print(f"\n[bold underline]{escape(sec.heading)}[/bold underline]  ({sec_pct}% {badge})")
        console.print(Markdown(sec.content_markdown))

        src_table = Table(box=box.SIMPLE, show_header=True, header_style="dim")
        src_table.add_column("ID", style="cyan", width=5)
        src_table.add_column("Source Used in Section", style="white")
        src_table.add_column("Tier", style="magenta", width=18)
        src_table.add_column("Cache", width=8)
        for sid in sec.source_ids:
            src = source_map.get(sid)
            if src:
                src_table.add_row(
                    escape(sid),
                    f"{escape(src.title[:70])} ({escape(src.domain)})",
                    src.authority_tier.value,
                    "CACHED" if src.from_cache else "LIVE",
                )
        console.print(src_table)

    if report.evidence_graph.conflicts:
        console.print("\n[bold red]WHERE SOURCES DISAGREED (CONFLICT DOSSIERS)[/bold red]")
        for k in report.evidence_graph.conflicts:
            status = "[green]RESOLVED[/green]" if k.resolved else "[red]UNRESOLVED DEBATE[/red]"
            body = (
                f"[bold]Type:[/bold] `{k.conflict_type.value}`  |  [bold]Status:[/bold] {status}\n"
                f"[bold cyan]Side A ({escape(', '.join(k.claim_a_ids))}):[/bold cyan] {escape(k.side_a_summary)}\n"
                f"[bold yellow]Side B ({escape(', '.join(k.claim_b_ids))}):[/bold yellow] {escape(k.side_b_summary)}\n"
                f"[bold]Analysis:[/bold] {escape(k.explanation)}"
            )
            if k.resolution_verdict:
                body += f"\n[bold green]Verdict:[/bold green] {escape(k.resolution_verdict)}"
            console.print(Panel(body, title=f"{escape(k.conflict_id)}: {escape(k.topic)}", border_style="red"))

    console.print(
        f"\n[dim]Tip: Inspect every step & verified quote offline with:[/dim] "
        f"[bold cyan]evidentia inspect {escape(report.run_id)}[/bold cyan]"
    )


@app.command()
def doctor() -> None:
    """Check your $0 API keys, search connectors, and local SQLite setup."""
    settings = _load_settings_or_fail("Doctor")
    table = Table(title="EVIDENTIA Environment & $0 Provider Health", box=box.ROUNDED)
    table.add_column("Component", style="bold")
    table.add_column("Status")
    table.add_column("Notes / Free Setup Link")

    def _status(ok: bool, optional: bool = False) -> str:
        if ok:
            return "[bold green]READY[/bold green]"
        return "[yellow]OPTIONAL[/yellow]" if optional else "[bold red]MISSING[/bold red]"

    table.add_row(
        "Google Gemini (Primary Deep LLM)",
        _status(bool(settings.gemini_api_key.strip()), optional=True),
        f"Model: {escape(settings.gemini_model)} — Free key: https://aistudio.google.com/apikey",
    )
    table.add_row(
        "Groq (Fast Extractor LLM)",
        _status(bool(settings.groq_api_key.strip()), optional=True),
        f"Model: {escape(settings.groq_model)} — Free key: https://console.groq.com/keys",
    )
    table.add_row(
        "OpenRouter (:free Fallback)",
        _status(bool(settings.openrouter_api_key.strip()), optional=True),
        f"Model: {escape(settings.openrouter_model)} — Free key: https://openrouter.ai/keys",
    )
    table.add_row(
        "Ollama (Optional Local Offline)",
        _status(bool(settings.ollama_base_url.strip()), optional=True),
        escape(settings.ollama_base_url) or "Not configured (optional)",
    )
    table.add_row(
        "Tavily Web Search (1,000/mo free)",
        _status(bool(settings.tavily_api_key.strip()), optional=True),
        "Free key: https://app.tavily.com/ (auto-falls back to DuckDuckGo if unset)",
    )
    table.add_row(
        "Keyless Sources (DDG + Wiki + arXiv + HN)",
        "[bold green]READY[/bold green]",
        "0 API keys required — always active!",
    )
    secrets = _collect_secret_values(settings)
    db_ready, db_display_path, db_note = _check_database_readiness(settings.evidentia_db_path, secrets)
    table.add_row(
        "SQLite Cache & Trace Store",
        "[bold green]READY[/bold green]" if db_ready else "[bold red]UNAVAILABLE[/bold red]",
        escape(db_note if db_ready else f"{db_display_path} — {db_note}"),
    )
    budgets = settings.effective_depth_budgets()
    table.add_row(
        "Source Budget Cap",
        f"[cyan]max {settings.evidentia_max_sources}[/cyan]",
        (
            f"quick <= {budgets['quick']}, standard <= {budgets['standard']}, "
            f"deep <= {budgets['deep']} (EVIDENTIA_MAX_SOURCES)"
        ),
    )
    console.print(table)

    if not settings.configured_llm_providers():
        console.print(
            Panel(
                "No LLM API key detected yet!\n"
                "1. Copy `.env.example` to `.env`\n"
                "2. Add at least ONE free, no-credit-card key (`GEMINI_API_KEY` or `GROQ_API_KEY`)\n"
                "3. Re-run `evidentia doctor`",
                title="Action Needed",
                border_style="yellow",
            )
        )

    if not db_ready:
        console.print(
            Panel(
                f"SQLite storage at `{escape(db_display_path)}` is unavailable:\n{escape(db_note)}",
                title="Storage Check Failed",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)


@app.command()
def research(
    topic: str = typer.Argument(
        ...,
        callback=_validate_research_topic,
        help="Research topic or question to investigate (3-500 characters).",
    ),
    depth: str = typer.Option(
        "standard",
        callback=_validate_research_depth,
        help="Research depth: quick (<=5) | standard (<=10) | deep (<=EVIDENTIA_MAX_SOURCES, default 14)",
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass SQLite cache and force fresh fetches."),
    no_skeptic: bool = typer.Option(False, "--no-skeptic", help="Disable the Adversarial Red-Team Skeptic."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Save full Markdown dossier to a file."),
) -> None:
    """Run an adversarial evidence-graph research investigation on a topic."""
    settings = _load_settings_or_fail("Research")
    if not settings.configured_llm_providers():
        console.print("[bold red]No free LLM API key configured.[/bold red] Run `evidentia doctor` for 1-minute $0 setup.")
        raise typer.Exit(code=1)

    if hasattr(settings, "effective_max_sources"):
        effective_budget = settings.effective_max_sources(depth)
        console.print(
            f"[dim]Depth: {escape(depth)} (up to {effective_budget} sources; cap {settings.evidentia_max_sources})[/dim]"
        )

    def _on_event(ev: ProgressEvent) -> None:
        style = STAGE_STYLE.get(ev.stage, "white")
        if ev.event_type == "stage_start":
            console.print(f"[{style}]>>> [{escape(ev.stage.upper())}][/{style}] {escape(ev.message)}")
        elif ev.event_type == "step_logged" and ev.step:
            cache_badge = " [bold green][CACHED][/bold green]" if ev.step.cache_hit else ""
            console.print(
                f"    [dim]#{ev.step.step_index:02d}[/dim] [{style}]{escape(ev.step.action)}[/{style}]{cache_badge} "
                f"-> {escape(ev.step.output_summary)} [dim]({ev.step.duration_ms}ms)[/dim]"
            )
        elif ev.event_type == "conflict_found":
            console.print(f"    [bold red]! {escape(ev.message)}[/bold red]")

    try:
        pipeline = ResearchPipeline.from_settings(settings)
        report = asyncio.run(
            pipeline.run(
                topic,
                depth=depth,
                use_cache=not no_cache,
                enable_skeptic=not no_skeptic,
                on_progress=_on_event,
            )
        )
    except typer.Exit:
        raise
    except KeyboardInterrupt:
        console.print("[yellow]Research cancelled by user.[/yellow]")
        raise typer.Exit(code=130)
    except Exception as exc:
        _fail_cli("Research", exc, settings)

    console.print("")
    _render_report_to_console(report)

    if out is not None:
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(report.markdown, encoding="utf-8")
        except OSError as exc:
            _fail_cli("Markdown Export", exc, settings)
        console.print(f"\n[green]Saved Markdown report to:[/green] {escape(str(out.resolve()))}")


@app.command()
def runs(limit: int = typer.Option(15, min=1, max=200, help="Max runs to display.")) -> None:
    """List past research runs stored in SQLite."""
    settings = _load_settings_or_fail("Runs")
    try:
        store = TraceStore(Database(settings.db_path))
        rows = store.list_runs(limit=limit)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_cli("Runs", exc, settings)

    if not rows:
        console.print("[dim]No research runs saved yet. Try `evidentia research \"...\"`![/dim]")
        return

    table = Table(title="Saved Research Runs", box=box.ROUNDED)
    table.add_column("Run ID", style="cyan")
    table.add_column("Topic")
    table.add_column("Depth", style="dim")
    table.add_column("Consensus", justify="right")
    table.add_column("Sources", justify="right")
    table.add_column("Conflicts", justify="right")
    table.add_column("Created (UTC)", style="dim")

    for r in rows:
        pct = f"{int(round(r['overall_consensus'] * 100))}%"
        table.add_row(
            escape(r["run_id"]),
            escape(r["topic"][:55]),
            escape(r["depth"]),
            pct,
            str(r["sources_count"]),
            str(r["conflicts_count"]),
            r["created_at"][:19],
        )
    console.print(table)


@app.command()
def inspect(
    run_id: Optional[str] = typer.Argument(
        None,
        callback=_validate_optional_run_id,
        help="Run ID to inspect (defaults to most recent run).",
    ),
    show_claims: bool = typer.Option(True, help="Show extracted atomic claims and quote receipts."),
) -> None:
    """Inspect every research step, cache hit, verified quote, and conflict offline (0 API calls)."""
    settings = _load_settings_or_fail("Inspect")
    try:
        store = TraceStore(Database(settings.db_path))
        if run_id is None:
            recent = store.list_runs(limit=1)
            if not recent:
                console.print("[red]No saved runs found.[/red]")
                raise typer.Exit(code=1)
            run_id = recent[0]["run_id"]
        report = store.get_report(run_id)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_cli("Inspect", exc, settings)

    if report is None:
        console.print(f"[red]Run `{escape(run_id)}` not found.[/red]")
        raise typer.Exit(code=1)

    console.print(
        Panel(
            f"[bold]{escape(report.topic)}[/bold]\n"
            f"Run ID: [cyan]{escape(report.run_id)}[/cyan] | Providers: {escape(', '.join(report.metrics.providers_used)) or 'n/a'} | "
            f"Tokens: {report.metrics.total_input_tokens} in / {report.metrics.total_output_tokens} out",
            title="STEP-BY-STEP TRACE INSPECTOR (OFFLINE · $0)",
            border_style="cyan",
        )
    )
    _render_demo_fixture_panel(report)

    step_table = Table(title=f"Research Steps ({len(report.steps)})", box=box.ROUNDED)
    step_table.add_column("#", width=4, style="dim")
    step_table.add_column("Stage", width=11)
    step_table.add_column("Action")
    step_table.add_column("Input")
    step_table.add_column("Output")
    step_table.add_column("Cache", width=7)
    step_table.add_column("ms", justify="right", width=7)

    for st in report.steps:
        style = STAGE_STYLE.get(st.stage, "white")
        step_table.add_row(
            str(st.step_index),
            f"[{style}]{escape(st.stage)}[/{style}]",
            escape(st.action),
            escape(st.input_summary[:45]),
            escape(st.output_summary[:55]),
            "[green]HIT[/green]" if st.cache_hit else "MISS",
            str(st.duration_ms),
        )
    console.print(step_table)

    if show_claims and report.evidence_graph.claims:
        claim_table = Table(title=f"Atomic Claims & Verbatim Quote Receipts ({len(report.evidence_graph.claims)})", box=box.ROUNDED)
        claim_table.add_column("ID", style="cyan", width=5)
        claim_table.add_column("Src", width=5)
        claim_table.add_column("Verified", width=9)
        claim_table.add_column("Cluster", style="magenta", width=16)
        claim_table.add_column("Claim & Verbatim Quote")
        for c in report.evidence_graph.claims:
            v_badge = "[green]VERIFIED[/green]" if c.quote_verified else "[yellow]UNVERIFIED[/yellow]"
            claim_table.add_row(
                escape(c.claim_id),
                escape(c.source_id),
                v_badge,
                escape(c.topic_cluster[:16]),
                _format_claim_receipt_cell(c),
            )
        console.print(claim_table)


@app.command(name="eval")
def run_eval(
    limit: int = typer.Option(3, min=MIN_EVAL_LIMIT, max=MAX_EVAL_LIMIT, help="Number of benchmark questions to run."),
    depth: str = typer.Option("quick", callback=_validate_eval_depth, help="Research depth during eval: quick | standard"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass cache during benchmark run."),
    list_only: bool = typer.Option(False, "--list", help="List available known-answer benchmark cases without running."),
) -> None:
    """Evaluate generated reports against Golden Q&A questions with known answers."""
    if list_only:
        try:
            cases = load_benchmarks()
        except Exception as exc:
            _fail_cli("Evaluation", exc)
        table = Table(title="Golden Benchmark Suite (Known-Answer Questions)", box=box.ROUNDED)
        table.add_column("Case ID", style="cyan")
        table.add_column("Category", style="magenta")
        table.add_column("Version / As-Of", style="dim")
        table.add_column("Expect Conflict?", width=16)
        table.add_column("Question")
        for c in cases:
            ver = c.ground_truth_version or "unversioned"
            ver_text = f"{ver} ({c.as_of_date})" if c.as_of_date else ver
            if c.time_sensitive:
                ver_text += " [time-sensitive]"
            table.add_row(
                escape(c.case_id),
                escape(c.category),
                escape(ver_text),
                "YES" if c.expect_contradiction else "NO",
                escape(c.question),
            )
        console.print(table)
        return

    settings = _load_settings_or_fail("Evaluation")
    if not settings.configured_llm_providers():
        console.print("[bold red]No free LLM API key configured.[/bold red] Run `evidentia doctor` first.")
        raise typer.Exit(code=1)

    console.print(f"[cyan]Running Golden Q&A Benchmark Suite ({limit} cases, depth={escape(depth)})...[/cyan]")
    try:
        pipeline = ResearchPipeline.from_settings(settings)
        suite_report = asyncio.run(
            run_eval_suite(pipeline, limit=limit, depth=depth, use_cache=not no_cache)
        )
    except typer.Exit:
        raise
    except KeyboardInterrupt:
        console.print("[yellow]Evaluation cancelled by user.[/yellow]")
        raise typer.Exit(code=130)
    except Exception as exc:
        _fail_cli("Evaluation", exc, settings)

    if suite_report.benchmark_suite_version:
        bench_summary = f"Benchmark: {suite_report.benchmark_suite_version}"
        if suite_report.benchmark_as_of_date:
            bench_summary += f" (as of {suite_report.benchmark_as_of_date})"
    else:
        bench_summary = "Legacy unversioned baseline"
    if (
        suite_report.fixture_total_cases is not None
        and len(suite_report.results) < suite_report.fixture_total_cases
    ):
        bench_summary += f" · {len(suite_report.results)}/{suite_report.fixture_total_cases} cases"
        if (
            suite_report.fixture_suite_version
            and suite_report.fixture_suite_version != suite_report.benchmark_suite_version
        ):
            bench_summary += f" (fixture: {suite_report.fixture_suite_version})"

    table = Table(
        title=(
            f"Evaluation Scorecard ({escape(suite_report.eval_id)}) — "
            f"Avg Composite: {suite_report.average_composite_score}/100 — {escape(bench_summary)}"
        ),
        box=box.ROUNDED,
    )
    table.add_column("Case ID", style="cyan")
    table.add_column("Benchmark", style="dim")
    table.add_column("Score", justify="right", style="bold")
    table.add_column("Fact Recall", justify="right")
    table.add_column("Citations", justify="right")
    table.add_column("Quote Verify", justify="right")
    table.add_column("Conflict Match", justify="center")
    table.add_column("Run ID", style="dim")

    for r in suite_report.results:
        score_color = "green" if r.composite_score >= 75 else "yellow" if r.composite_score >= 55 else "red"
        case_ver = r.benchmark_version or "unversioned"
        if r.as_of_date:
            case_ver = f"{case_ver} ({r.as_of_date})"
        table.add_row(
            escape(r.case_id),
            escape(case_ver),
            f"[{score_color}]{r.composite_score:.1f}[/{score_color}]",
            f"{int(r.fact_recall * 100)}%",
            f"{int(r.deterministic.citation_integrity_rate * 100)}%",
            f"{int(r.deterministic.quote_verification_rate * 100)}%",
            "[green]PASS[/green]" if r.contradiction_match else "[red]MISS[/red]",
            escape(r.run_id),
        )
    console.print(table)


@cache_app.command("stats")
def cache_stats() -> None:
    """Show SQLite cache entries and total API calls saved."""
    settings = _load_settings_or_fail("Cache Stats")
    try:
        cache = ResearchCache(Database(settings.db_path), ttl_hours=settings.evidentia_cache_ttl_hours)
        st = cache.stats()
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_cli("Cache Stats", exc, settings)
    table = Table(title="SQLite Cache Statistics", box=box.ROUNDED)
    table.add_column("Metric", style="bold")
    table.add_column("Value", style="cyan", justify="right")
    for k, v in st.items():
        table.add_row(k.replace("_", " ").title(), str(v))
    console.print(table)


@cache_app.command("clear")
def cache_clear(expired_only: bool = typer.Option(False, "--expired-only", help="Delete only expired entries.")) -> None:
    """Clear cached search results and web pages."""
    settings = _load_settings_or_fail("Cache Clear")
    try:
        cache = ResearchCache(Database(settings.db_path), ttl_hours=settings.evidentia_cache_ttl_hours)
        deleted = cache.clear(expired_only=expired_only)
    except typer.Exit:
        raise
    except Exception as exc:
        _fail_cli("Cache Clear", exc, settings)
    console.print(
        f"[green]Cleared cache:[/green] {deleted['deleted_search_entries']} search entries, "
        f"{deleted['deleted_page_entries']} page entries."
    )


@app.command()
def serve(
    host: str = typer.Option(
        "127.0.0.1",
        callback=_validate_local_bind_host,
        help="Local loopback host to bind (127.0.0.1, localhost, or ::1).",
    ),
    port: int = typer.Option(8000, min=1, max=65535, help="Port to serve the FastAPI backend."),
) -> None:
    """Start the FastAPI backend and the Evidentia web workbench."""
    import uvicorn

    display_host = f"[{host}]" if ":" in host else host
    console.print(
        f"[bold green]Starting EVIDENTIA Investigative Workbench at http://{escape(display_host)}:{port}[/bold green]"
    )
    console.print("[dim]Open that URL in your browser and click 'Open the example report' or ask a question.[/dim]")
    uvicorn.run("evidentia.api.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
