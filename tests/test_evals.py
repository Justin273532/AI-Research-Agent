"""Tests for deterministic evaluators (0-LLM trust metrics) and composite score math."""

from __future__ import annotations

import json
from pathlib import Path

from evidentia.api.demo_data import build_demo_report
from evidentia.evals.deterministic import evaluate_deterministic
from evidentia.evals.judge import compute_composite_score, _reconcile_ground_truth_matches
from evidentia.engine.synthesizer import (
    extract_inline_citations,
    sanitize_inline_citations,
    synthesize_report_sections,
)
from evidentia.evals.runner import load_benchmarks
from evidentia.llm.base import BaseLLMProvider, LLMResponse
from evidentia.llm.router import LLMRouter

_SHARED_CITATION_FIXTURES = Path(__file__).parent / "fixtures" / "mixed_citation_fixtures.json"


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


def test_no_sources_or_citations_do_not_receive_perfect_integrity() -> None:
    report = build_demo_report()
    report.sources = []
    report.sections = []
    report.executive_summary = ""
    assert evaluate_deterministic(report).citation_integrity_rate == 0.0


def test_eval_reconciliation_preserves_meaningful_numeric_punctuation() -> None:
    expected = ["The observed metric is -50.1 percent"]
    assert _reconcile_ground_truth_matches(["The observed metric is 50.1 percent"], expected) == []
    assert _reconcile_ground_truth_matches(["The observed metric is -50.1 percent is false"], expected) == []
    assert _reconcile_ground_truth_matches(["  THE OBSERVED METRIC IS -50.1 PERCENT "], expected) == expected


def test_citation_cleanup_preserves_markdown_line_breaks() -> None:
    text = "Paragraph\n[S1]\n\nNext\n[S9]"
    cleaned, removed = sanitize_inline_citations(text, {"S1"})
    assert cleaned == "Paragraph\n[S1]\n\nNext\n"
    assert removed == ["S9"]


def test_shared_mixed_citation_fixtures_backend_parity() -> None:
    fixtures = json.loads(_SHARED_CITATION_FIXTURES.read_text(encoding="utf-8"))
    valid_ids = set(fixtures["valid_source_ids"])

    for case in fixtures["cases"]:
        assert extract_inline_citations(case["text"]) == case["expected_extracted"], case["name"]
        cleaned, removed = sanitize_inline_citations(case["text"], valid_ids)
        assert cleaned == case["expected_sanitized"], case["name"]
        assert removed == case["expected_removed"], case["name"]


def test_deterministic_eval_accounts_for_mixed_groups_and_ignores_code_and_claim_only() -> None:
    # 1. Legacy/uncleaned report with mixed [S99, C2] must record S99 and lower integrity (no inflation)
    report = build_demo_report()
    report.executive_summary = "Summary [S1, C1]."
    report.sections = report.sections[:1]
    report.sections[0].content_markdown = "Supported [S1, C1] and hallucinated [S99, C2]."
    metrics = evaluate_deterministic(report)
    assert metrics.invalid_citations == ["S99"]
    assert metrics.citation_integrity_rate == round(2 / 3, 3)

    # 2. Claim-only [C1] and code literals `[S1]` must NEVER inflate citation integrity above 0.0
    report_claim_only = build_demo_report()
    report_claim_only.executive_summary = "Only claim ref [C1] and inline `[S1]`."
    report_claim_only.sections = report_claim_only.sections[:1]
    report_claim_only.sections[0].content_markdown = "```python\nx = a[S1]\n```\nMore [C2; C3]."
    metrics_zero = evaluate_deterministic(report_claim_only)
    assert metrics_zero.citation_integrity_rate == 0.0
    assert metrics_zero.invalid_citations == []

    # 3. Code literals `[S99]` are not falsely flagged, while unclosed fence in summary cannot hide section S99
    report_code = build_demo_report()
    report_code.executive_summary = "Valid [S1].\n```text\n[S88, C1]\n"
    report_code.sections = report_code.sections[:1]
    report_code.sections[0].content_markdown = "Real section error [S99, C2] and safe `[S77]`."
    metrics_code = evaluate_deterministic(report_code)
    assert metrics_code.invalid_citations == ["S99"]
    assert metrics_code.citation_integrity_rate == 0.5


async def test_synthesizer_reconciles_mixed_citations_and_ignores_code_literals() -> None:
    report = build_demo_report()

    class _MixedCiteSynthLLM(BaseLLMProvider):
        name = "mock-deep"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2):
            payload = {
                "executive_summary": "Overview [S1, C1] and bad [S99, C2].",
                "sections": [
                    {
                        "heading": "Mixed Grammar",
                        "content_markdown": "Fact [S1, C1] and [C2]. Code `[S2]` stays literal [S88; C3].",
                        "source_ids": [],
                        "claim_ids": [],
                    }
                ],
            }
            return LLMResponse(text=json.dumps(payload), provider=self.name, model=self.model)

    router = LLMRouter(deep_providers=[_MixedCiteSynthLLM()], min_interval_seconds=0.0, retry_base_delay=0.0)
    summary, sections, _, _, removed = await synthesize_report_sections(
        router, "Mixed Citations", report.sources, report.evidence_graph
    )
    assert summary == "Overview [S1] and bad."
    assert sections[0].content_markdown == "Fact [S1] and. Code `[S2]` stays literal."
    assert sections[0].source_ids == ["S1"]  # S1 reconciled from [S1, C1]; `[S2]` in code NOT reconciled!
    assert sorted(removed) == ["S88", "S99"]


def test_deterministic_eval_handles_indented_blockquoted_code_ref_links_and_escaped_backticks() -> None:
    # 1. Indented code and blockquoted fenced/indented code must NOT pollute integrity or invalid_citations
    report_code = build_demo_report()
    report_code.executive_summary = "Summary [S1].\n\n    values = [S99, C2]\n"
    report_code.sections = report_code.sections[:1]
    report_code.sections[0].content_markdown = (
        "> Quoted note [S1].\n>\n> ```python\n> values = [S99, C2]\n> ```\n>\n>     indented = [S88, C3]"
    )
    metrics_code = evaluate_deterministic(report_code)
    assert metrics_code.invalid_citations == []
    assert metrics_code.citation_integrity_rate == 1.0

    # 2. Reference-style Markdown link `[guide][S1]` with `[S1]: url` must NOT inflate integrity
    report_ref = build_demo_report()
    report_ref.executive_summary = "Read the [guide][S1].\n\n[S1]: https://example.org/guide"
    report_ref.sections = report_ref.sections[:1]
    report_ref.sections[0].content_markdown = "Also see [S1][] and [alt][S1].\n\n[S1]: https://example.org/guide"
    metrics_ref = evaluate_deterministic(report_ref)
    assert metrics_ref.citation_integrity_rate == 0.0
    assert metrics_ref.invalid_citations == []

    # 3. Escaped backticks in prose must NOT hide invalid `[S99]` citations
    report_escaped = build_demo_report()
    report_escaped.executive_summary = "Valid [S1]."
    report_escaped.sections = report_escaped.sections[:1]
    report_escaped.sections[0].content_markdown = r"Use \`not code\` [S99, C2] and `code\` [S88]."
    metrics_escaped = evaluate_deterministic(report_escaped)
    assert sorted(metrics_escaped.invalid_citations) == ["S88", "S99"]
    assert metrics_escaped.citation_integrity_rate == round(1 / 3, 3)
