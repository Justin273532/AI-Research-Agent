"""Golden Benchmark Suite Runner — executes research + evaluation & tracks score history."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import uuid

from evidentia.engine.pipeline import ResearchPipeline
from evidentia.evals.judge import evaluate_report_against_case
from evidentia.models.schemas import BenchmarkCase, CaseEvalResult, EvalSuiteReport

DEFAULT_BENCHMARK_PATH = Path(__file__).parent / "benchmarks.json"


def load_benchmarks(path: Path | None = None) -> list[BenchmarkCase]:
    target = path or DEFAULT_BENCHMARK_PATH
    data = json.loads(target.read_text(encoding="utf-8"))
    return [BenchmarkCase.model_validate(item) for item in data]


async def run_eval_suite(
    pipeline: ResearchPipeline,
    *,
    benchmark_path: Path | None = None,
    limit: int | None = None,
    depth: str = "quick",
    use_cache: bool = True,
) -> EvalSuiteReport:
    """Run the research pipeline across benchmark questions with known answers and save scores."""
    cases = load_benchmarks(benchmark_path)
    if limit is not None and limit > 0:
        cases = cases[:limit]

    results: list[CaseEvalResult] = []
    for case in cases:
        report = await pipeline.run(
            case.question,
            depth=depth,
            use_cache=use_cache,
            enable_skeptic=True,
        )
        case_result = await evaluate_report_against_case(pipeline.router, case, report)
        results.append(case_result)

    n = max(1, len(results))
    suite_report = EvalSuiteReport(
        eval_id=f"eval_{uuid.uuid4().hex[:8]}",
        suite_name=(benchmark_path.stem if benchmark_path else "default"),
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
