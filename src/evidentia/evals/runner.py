"""Golden Benchmark Suite Runner — executes research + evaluation & tracks score history."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import uuid

from evidentia.engine.pipeline import ResearchPipeline
from evidentia.evals.judge import evaluate_report_against_case
from evidentia.models.schemas import BenchmarkCase, CaseEvalResult, EvalSuiteReport
from evidentia.retrieval.extractor import normalize_date

DEFAULT_BENCHMARK_PATH = Path(__file__).parent / "benchmarks.json"
MIN_EVAL_LIMIT = 1
MAX_EVAL_LIMIT = 10
VALID_EVAL_DEPTHS = frozenset({"quick", "standard"})


def _validate_benchmark_case_metadata(case: BenchmarkCase) -> BenchmarkCase:
    if case.as_of_date is not None:
        normalized = normalize_date(case.as_of_date)
        if not normalized or len(normalized) != 10:
            raise ValueError(
                f"Benchmark case '{case.case_id}' has invalid as_of_date {case.as_of_date!r}; expected YYYY-MM-DD."
            )
    if case.time_sensitive:
        if not case.as_of_date:
            raise ValueError(
                f"Time-sensitive benchmark case '{case.case_id}' must specify as_of_date."
            )
        if not case.ground_truth_version or case.ground_truth_version == "unversioned":
            raise ValueError(
                f"Time-sensitive benchmark case '{case.case_id}' must specify ground_truth_version."
            )
        if not case.review_policy.strip():
            raise ValueError(
                f"Time-sensitive benchmark case '{case.case_id}' must specify an evidence review_policy."
            )
    return case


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
        explicit_version = raw.get("suite_version")
        explicit_as_of = raw.get("as_of_date")
        items = raw.get("cases")
        if not isinstance(items, list):
            raise ValueError("Benchmark suite object must contain a 'cases' list.")
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Benchmark fixture must be a JSON list or a suite object with 'cases'.")

    cases = [_validate_benchmark_case_metadata(BenchmarkCase.model_validate(item)) for item in items]

    if explicit_as_of is not None:
        normalized_suite_date = normalize_date(explicit_as_of)
        if not normalized_suite_date or len(normalized_suite_date) != 10:
            raise ValueError(f"Benchmark suite has invalid as_of_date {explicit_as_of!r}; expected YYYY-MM-DD.")

    versions = sorted({c.ground_truth_version for c in cases if c.ground_truth_version and c.ground_truth_version != "unversioned"})
    dates = sorted({c.as_of_date for c in cases if c.as_of_date})
    suite_version = explicit_version or (versions[0] if len(versions) == 1 else (",".join(versions) if versions else None))
    suite_as_of = explicit_as_of or (dates[-1] if dates else None)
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

    cases, suite_version, suite_as_of = load_benchmark_suite(benchmark_path)
    if limit is not None:
        cases = cases[:limit]
    if not cases:
        raise ValueError("Benchmark suite contains no cases to evaluate.")

    results: list[CaseEvalResult] = []
    for case in cases:
        report = await pipeline.run(
            case.question,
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
        benchmark_suite_version=suite_version,
        benchmark_as_of_date=suite_as_of,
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
