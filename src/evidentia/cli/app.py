"""EVIDENTIA CLI — Sleek Rich + Typer terminal workbench for adversarial AI research."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
import typer

from evidentia.config import get_settings
from evidentia.engine.pipeline import ResearchPipeline
from evidentia.evals.runner import load_benchmarks, run_eval_suite
from evidentia.models.events import ProgressEvent
from evidentia.models.schemas import ResearchReport
from evidentia.security import normalize_local_bind_host
from evidentia.storage.cache import ResearchCache
from evidentia.storage.database import Database
from evidentia.storage.trace_store import TraceStore

app = typer.Typer(
    name="evidentia",
    help="EVIDENTIA — $0 Adversarial Evidence-Graph AI Research Engine (CLI + GUI)",
    no_args_is_help=True,
)
cache_app = typer.Typer(help="Inspect or clear the SQLite query/page cache.")
app.add_typer(cache_app, name="cache")

console = Console()

def _validate_research_depth(value: str) -> str:
    if value not in {"quick", "standard", "deep"}:
        raise typer.BadParameter("Depth must be quick, standard or deep.")
    return value


def _validate_eval_depth(value: str) -> str:
    if value not in {"quick", "standard"}:
        raise typer.BadParameter("Depth must be quick or standard.")
    return value


def _validate_local_bind_host(value: str) -> str:
    normalized = normalize_local_bind_host(value)
    if normalized is None:
        raise typer.BadParameter(
            "Only local loopback hosts are supported (127.0.0.1, localhost, or ::1)."
        )
    return normalized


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
    settings = get_settings()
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
    table.add_row(
        "SQLite Cache & Trace Store",
        "[bold green]READY[/bold green]",
        escape(str(settings.db_path.resolve())),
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


@app.command()
def research(
    topic: str = typer.Argument(..., help="Research topic or question to investigate."),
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
    settings = get_settings()
    if not settings.configured_llm_providers():
        console.print("[bold red]No free LLM API key configured.[/bold red] Run `evidentia doctor` for 1-minute $0 setup.")
        raise typer.Exit(code=1)

    if hasattr(settings, "effective_max_sources"):
        effective_budget = settings.effective_max_sources(depth)
        console.print(
            f"[dim]Depth: {escape(depth)} (up to {effective_budget} sources; cap {settings.evidentia_max_sources})[/dim]"
        )

    pipeline = ResearchPipeline.from_settings(settings)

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

    report = asyncio.run(
        pipeline.run(
            topic,
            depth=depth,
            use_cache=not no_cache,
            enable_skeptic=not no_skeptic,
            on_progress=_on_event,
        )
    )
    console.print("")
    _render_report_to_console(report)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.markdown, encoding="utf-8")
        console.print(f"\n[green]Saved Markdown report to:[/green] {escape(str(out.resolve()))}")


@app.command()
def runs(limit: int = typer.Option(15, min=1, max=200, help="Max runs to display.")) -> None:
    """List past research runs stored in SQLite."""
    settings = get_settings()
    store = TraceStore(Database(settings.db_path))
    rows = store.list_runs(limit=limit)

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
    run_id: Optional[str] = typer.Argument(None, help="Run ID to inspect (defaults to most recent run)."),
    show_claims: bool = typer.Option(True, help="Show extracted atomic claims and quote receipts."),
) -> None:
    """Inspect every research step, cache hit, verified quote, and conflict offline (0 API calls)."""
    settings = get_settings()
    store = TraceStore(Database(settings.db_path))

    if run_id is None:
        recent = store.list_runs(limit=1)
        if not recent:
            console.print("[red]No saved runs found.[/red]")
            raise typer.Exit(code=1)
        run_id = recent[0]["run_id"]

    report = store.get_report(run_id)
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
                f"{escape(c.statement)}\n[dim]\"{escape(c.verbatim_quote[:110])}\"[/dim]",
            )
        console.print(claim_table)


@app.command(name="eval")
def run_eval(
    limit: int = typer.Option(3, min=1, max=10, help="Number of benchmark questions to run."),
    depth: str = typer.Option("quick", callback=_validate_eval_depth, help="Research depth during eval: quick | standard"),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass cache during benchmark run."),
    list_only: bool = typer.Option(False, "--list", help="List available known-answer benchmark cases without running."),
) -> None:
    """Evaluate generated reports against Golden Q&A questions with known answers."""
    if list_only:
        cases = load_benchmarks()
        table = Table(title="Golden Benchmark Suite (Known-Answer Questions)", box=box.ROUNDED)
        table.add_column("Case ID", style="cyan")
        table.add_column("Category", style="magenta")
        table.add_column("Expect Conflict?", width=16)
        table.add_column("Question")
        for c in cases:
            table.add_row(c.case_id, c.category, "YES" if c.expect_contradiction else "NO", c.question)
        console.print(table)
        return

    settings = get_settings()
    if not settings.configured_llm_providers():
        console.print("[bold red]No free LLM API key configured.[/bold red] Run `evidentia doctor` first.")
        raise typer.Exit(code=1)

    pipeline = ResearchPipeline.from_settings(settings)
    console.print(f"[cyan]Running Golden Q&A Benchmark Suite ({limit} cases, depth={depth})...[/cyan]")
    suite_report = asyncio.run(
        run_eval_suite(pipeline, limit=limit, depth=depth, use_cache=not no_cache)
    )

    table = Table(
        title=f"Evaluation Scorecard ({suite_report.eval_id}) — Avg Composite: {suite_report.average_composite_score}/100",
        box=box.ROUNDED,
    )
    table.add_column("Case ID", style="cyan")
    table.add_column("Score", justify="right", style="bold")
    table.add_column("Fact Recall", justify="right")
    table.add_column("Citations", justify="right")
    table.add_column("Quote Verify", justify="right")
    table.add_column("Conflict Match", justify="center")
    table.add_column("Run ID", style="dim")

    for r in suite_report.results:
        score_color = "green" if r.composite_score >= 75 else "yellow" if r.composite_score >= 55 else "red"
        table.add_row(
            r.case_id,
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
    settings = get_settings()
    cache = ResearchCache(Database(settings.db_path), ttl_hours=settings.evidentia_cache_ttl_hours)
    st = cache.stats()
    table = Table(title="SQLite Cache Statistics", box=box.ROUNDED)
    table.add_column("Metric", style="bold")
    table.add_column("Value", style="cyan", justify="right")
    for k, v in st.items():
        table.add_row(k.replace("_", " ").title(), str(v))
    console.print(table)


@cache_app.command("clear")
def cache_clear(expired_only: bool = typer.Option(False, "--expired-only", help="Delete only expired entries.")) -> None:
    """Clear cached search results and web pages."""
    settings = get_settings()
    cache = ResearchCache(Database(settings.db_path), ttl_hours=settings.evidentia_cache_ttl_hours)
    deleted = cache.clear(expired_only=expired_only)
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
