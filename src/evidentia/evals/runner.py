"""Golden Benchmark Suite Runner — executes research + evaluation & tracks score history."""

from __future__ import annotations

import asyncio
from datetime import date
import json
from pathlib import Path
import re
import uuid

from evidentia.engine.pipeline import ResearchPipeline
from evidentia.evals.judge import evaluate_report_against_case
from evidentia.models.schemas import BenchmarkCase, CaseEvalResult, EvalSuiteReport

DEFAULT_BENCHMARK_PATH = Path(__file__).parent / "benchmarks.json"
MIN_EVAL_LIMIT = 1
MAX_EVAL_LIMIT = 10
VALID_EVAL_DEPTHS = frozenset({"quick", "standard"})
_STRICT_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def _validate_strict_iso_date(value: object, *, context: str) -> str:
    """Strictly validate a canonical `YYYY-MM-DD` Gregorian calendar date."""
    if not isinstance(value, str):
        raise ValueError(f"{context} has non-string as_of_date {value!r}; expected YYYY-MM-DD.")
    match = _STRICT_ISO_DATE_RE.fullmatch(value)
    if not match:
        raise ValueError(f"{context} has invalid as_of_date {value!r}; expected strict YYYY-MM-DD.")
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (1900 <= year <= 2100):
        raise ValueError(f"{context} has out-of-range as_of_date {value!r}; expected year 1900-2100.")
    try:
        date(year, month, day)
    except ValueError as exc:
        raise ValueError(f"{context} has impossible calendar date {value!r}.") from exc
    return value


def _validate_version_label(value: object, *, context: str, allow_unversioned: bool = True) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{context} has invalid empty or untrimmed version {value!r}.")
    if not allow_unversioned and value == "unversioned":
        raise ValueError(f"{context} must specify a concrete ground_truth_version.")
    return value


def _validate_benchmark_case_metadata(case: BenchmarkCase) -> BenchmarkCase:
    ctx = f"Benchmark case '{case.case_id}'"
    _validate_version_label(
        case.ground_truth_version,
        context=ctx,
        allow_unversioned=not case.time_sensitive,
    )
    if case.as_of_date is not None:
        _validate_strict_iso_date(case.as_of_date, context=ctx)
    if case.time_sensitive:
        if not case.as_of_date:
            raise ValueError(f"Time-sensitive {ctx} must specify as_of_date (YYYY-MM-DD).")
        if not case.review_policy.strip():
            raise ValueError(f"Time-sensitive {ctx} must specify an evidence review_policy.")
    return case


def _summarize_case_metadata(cases: list[BenchmarkCase]) -> tuple[str | None, str | None]:
    """Derive `(version_summary, latest_as_of_date)` strictly from the given evaluated cases."""
    versions = sorted(
        {
            c.ground_truth_version
            for c in cases
            if c.ground_truth_version and c.ground_truth_version != "unversioned"
        }
    )
    dates = sorted({c.as_of_date for c in cases if c.as_of_date})
    version_summary = versions[0] if len(versions) == 1 else (",".join(versions) if versions else None)
    latest_date = dates[-1] if dates else None
    return version_summary, latest_date


def build_benchmark_research_topic(case: BenchmarkCase) -> str:
    """Anchor time-sensitive benchmark questions to their `as_of_date` without leaking ground truth."""
    question = case.question.strip()
    if not case.time_sensitive or not case.as_of_date:
        return question
    if case.as_of_date in question:
        return question
    return f"{question} (evaluate evidence as of {case.as_of_date})"


def load_benchmark_suite(path: Path | None = None) -> tuple[list[BenchmarkCase], str | None, str | None]:
    """Load benchmarks plus derived `(suite_version, suite_as_of_date)` metadata.

    Accepts both the historical JSON list format and an optional versioned envelope dict
    (`{"suite_version": ..., "as_of_date": ..., "cases": [...]}`).
    """
    target = path or DEFAULT_BENCHMARK_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))

    explicit_version: str | None = None
    explicit_as_of: str | None = None
    if isinstance(raw, dict):
        if "suite_version" in raw and raw["suite_version"] is not None:
            explicit_version = _validate_version_label(
                raw["suite_version"],
                context="Benchmark suite envelope",
                allow_unversioned=False,
            )
        if "as_of_date" in raw and raw["as_of_date"] is not None:
            explicit_as_of = _validate_strict_iso_date(
                raw["as_of_date"],
                context="Benchmark suite envelope",
            )
        items = raw.get("cases")
        if not isinstance(items, list):
            raise ValueError("Benchmark suite object must contain a 'cases' list.")
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Benchmark fixture must be a JSON list or a suite object with 'cases'.")

    cases = [_validate_benchmark_case_metadata(BenchmarkCase.model_validate(item)) for item in items]
    derived_version, derived_date = _summarize_case_metadata(cases)
    suite_version = explicit_version or derived_version
    suite_as_of = explicit_as_of or derived_date
    return cases, suite_version, suite_as_of


def load_benchmarks(path: Path | None = None) -> list[BenchmarkCase]:
    cases, _, _ = load_benchmark_suite(path)
    return cases


async def run_eval_suite(
    pipeline: ResearchPipeline,
    *,
    benchmark_path: Path | None = None,
    limit: int | None = None,
    depth: str = "quick",
    use_cache: bool = True,
) -> EvalSuiteReport:
    """Run the research pipeline across benchmark questions with known answers and save scores."""
    if limit is not None:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < MIN_EVAL_LIMIT
            or limit > MAX_EVAL_LIMIT
        ):
            raise ValueError(
                f"Invalid eval limit: {limit!r}. Must be an integer between "
                f"{MIN_EVAL_LIMIT} and {MAX_EVAL_LIMIT}, or None for the full suite."
            )
    if depth not in VALID_EVAL_DEPTHS:
        raise ValueError(
            f"Invalid eval depth: {depth!r}. Expected one of {sorted(VALID_EVAL_DEPTHS)}."
        )

    all_cases, fixture_suite_version, fixture_suite_as_of = load_benchmark_suite(benchmark_path)
    total_fixture_cases = len(all_cases)
    cases = all_cases[:limit] if limit is not None else all_cases
    if not cases:
        raise ValueError("Benchmark suite contains no cases to evaluate.")

    # Derive evaluated metadata strictly from the executed subset so partial runs never
    # imply unexecuted benchmark versions or later as-of dates were evaluated.
    eval_version, eval_as_of = _summarize_case_metadata(cases)
    if eval_version is None and len(cases) == total_fixture_cases:
        eval_version = fixture_suite_version
    if eval_as_of is None and len(cases) == total_fixture_cases:
        eval_as_of = fixture_suite_as_of

    results: list[CaseEvalResult] = []
    for case in cases:
        research_topic = build_benchmark_research_topic(case)
        report = await pipeline.run(
            research_topic,
            depth=depth,
            use_cache=use_cache,
            enable_skeptic=True,
        )
        case_result = await evaluate_report_against_case(pipeline.router.scoped(), case, report)
        results.append(case_result)

    n = max(1, len(results))
    suite_report = EvalSuiteReport(
        eval_id=f"eval_{uuid.uuid4().hex[:8]}",
        suite_name=(benchmark_path.stem if benchmark_path else "default"),
        benchmark_suite_version=eval_version,
        benchmark_as_of_date=eval_as_of,
        fixture_suite_version=fixture_suite_version,
        fixture_total_cases=total_fixture_cases,
        average_composite_score=round(sum(r.composite_score for r in results) / n, 1),
        average_fact_recall=round(sum(r.fact_recall for r in results) / n, 3),
        average_citation_integrity=round(
            sum(r.deterministic.citation_integrity_rate for r in results) / n, 3
        ),
        contradiction_accuracy=round(
            sum(1 for r in results if r.contradiction_match) / n, 3
        ),
        results=results,
    )
    await asyncio.to_thread(pipeline.trace_store.save_eval_report, suite_report)
    return suite_report
