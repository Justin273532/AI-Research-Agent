"""Tests for deterministic evaluators (0-LLM trust metrics) and composite score math."""

from __future__ import annotations

from evidentia.api.demo_data import build_demo_report
from evidentia.evals.deterministic import evaluate_deterministic
from evidentia.evals.judge import compute_composite_score
from evidentia.evals.runner import load_benchmarks


def test_deterministic_eval_passes_on_grounded_demo_report() -> None:
    report = build_demo_report()
    metrics = evaluate_deterministic(report)
    assert metrics.citation_integrity_rate == 1.0
    assert metrics.section_source_coverage == 1.0
    assert metrics.quote_verification_rate == 1.0
    assert metrics.invalid_citations == []
    assert metrics.uncited_sections == []


def test_deterministic_eval_catches_hallucinated_citation_and_uncited_section() -> None:
    report = build_demo_report()
    report.sections[0].content_markdown += " Fabricated claim [S99]."
    report.sections[1].source_ids = []

    metrics = evaluate_deterministic(report)
    assert "S99" in metrics.invalid_citations
    assert metrics.citation_integrity_rate < 1.0
    assert report.sections[1].heading in metrics.uncited_sections
    assert metrics.section_source_coverage < 1.0


def test_benchmarks_json_loads_cleanly() -> None:
    cases = load_benchmarks()
    assert len(cases) >= 5
    assert any(c.expect_contradiction for c in cases)
    assert any(not c.expect_contradiction for c in cases)


def test_composite_score_bounds() -> None:
    perfect = compute_composite_score(
        fact_recall=1.0,
        myth_avoidance=1.0,
        citation_integrity=1.0,
        section_coverage=1.0,
        quote_verification=1.0,
        contradiction_match=True,
    )
    assert perfect == 100.0
