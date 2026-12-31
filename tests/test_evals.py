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


def test_default_benchmarks_declare_version_as_of_and_review_policy() -> None:
    import re
    from evidentia.evals.runner import load_benchmark_suite

    cases, suite_version, suite_as_of = load_benchmark_suite()
    assert len(cases) >= 5
    assert suite_version == "2026.06.v1"
    assert suite_as_of == "2026-06-01"

    by_id = {c.case_id: c for c in cases}
    for cid in ("bench_solid_state_batteries", "bench_python_gil", "bench_coffee_health_debate"):
        assert by_id[cid].time_sensitive is True
    for cid in ("bench_transformer_2017", "bench_cap_theorem"):
        assert by_id[cid].time_sensitive is False

    for case in cases:
        assert case.ground_truth_version and case.ground_truth_version != "unversioned"
        assert case.as_of_date and re.fullmatch(r"\d{4}-\d{2}-\d{2}", case.as_of_date)
        assert case.review_policy.strip()
        if case.time_sensitive:
            assert not re.search(r"\btoday\b", case.question, flags=re.IGNORECASE), case.case_id


def test_load_benchmark_suite_validates_time_sensitive_metadata_and_accepts_legacy_and_envelope(
    tmp_path: Path,
) -> None:
    import pytest
    from evidentia.evals.runner import load_benchmark_suite

    # 1. Legacy unversioned non-time-sensitive fixture continues to load cleanly
    legacy_path = tmp_path / "legacy_bench.json"
    legacy_path.write_text(
        json.dumps([
            {
                "case_id": "legacy_1",
                "question": "Settled question?",
                "category": "settled_fact",
                "expected_facts": ["Fact A"],
            }
        ]),
        encoding="utf-8",
    )
    legacy_cases, legacy_ver, legacy_date = load_benchmark_suite(legacy_path)
    assert len(legacy_cases) == 1
    assert legacy_cases[0].ground_truth_version == "unversioned"
    assert legacy_ver is None and legacy_date is None

    # 2. Envelope format with suite_version and as_of_date loads cleanly
    env_path = tmp_path / "envelope_bench.json"
    env_path.write_text(
        json.dumps({
            "suite_version": "2026.07.v2",
            "as_of_date": "2026-07-15",
            "cases": [
                {
                    "case_id": "env_1",
                    "question": "As of July 2026, what is status X?",
                    "category": "contested_timeline",
                    "ground_truth_version": "2026.07.v2",
                    "as_of_date": "2026-07-15",
                    "time_sensitive": True,
                    "review_policy": "Review semi-annually against primary disclosures.",
                    "expected_facts": ["Fact X"],
                }
            ],
        }),
        encoding="utf-8",
    )
    env_cases, env_ver, env_date = load_benchmark_suite(env_path)
    assert len(env_cases) == 1
    assert env_ver == "2026.07.v2"
    assert env_date == "2026-07-15"

    # 3. Time-sensitive metadata, non-canonical dates (incl. PDF dates), and empty/whitespace versions are rejected
    bad_fixtures = [
        [{"case_id": "b1", "question": "Q?", "category": "c", "expected_facts": ["F"], "time_sensitive": True}],
        [{
            "case_id": "b2",
            "question": "Q?",
            "category": "c",
            "expected_facts": ["F"],
            "time_sensitive": True,
            "as_of_date": "2026-06-01",
            "review_policy": "Review annually.",
        }],
        [{
            "case_id": "b3",
            "question": "Q?",
            "category": "c",
            "expected_facts": ["F"],
            "time_sensitive": True,
            "as_of_date": "2026-06-01",
            "ground_truth_version": "2026.06.v1",
        }],
        [{"case_id": "b4", "question": "Q?", "category": "c", "expected_facts": ["F"], "as_of_date": "2026-02-31"}],
        [{"case_id": "b5", "question": "Q?", "category": "c", "expected_facts": ["F"], "as_of_date": "D:20260601120000Z"}],
        [{"case_id": "b6", "question": "Q?", "category": "c", "expected_facts": ["F"], "as_of_date": "June 1, 2026"}],
        [{"case_id": "b7", "question": "Q?", "category": "c", "expected_facts": ["F"], "as_of_date": "2026/06/01"}],
        [{"case_id": "b8", "question": "Q?", "category": "c", "expected_facts": ["F"], "as_of_date": "2026-6-1"}],
        [{"case_id": "b9", "question": "Q?", "category": "c", "expected_facts": ["F"], "as_of_date": "2026-06-01T00:00:00Z"}],
        [{"case_id": "b10", "question": "Q?", "category": "c", "expected_facts": ["F"], "as_of_date": " 2026-06-01 "}],
        [{"case_id": "b11", "question": "Q?", "category": "c", "expected_facts": ["F"], "ground_truth_version": ""}],
        [{"case_id": "b12", "question": "Q?", "category": "c", "expected_facts": ["F"], "ground_truth_version": "   "}],
        {
            "suite_version": "   ",
            "as_of_date": "2026-06-01",
            "cases": [{"case_id": "b13", "question": "Q?", "category": "c", "expected_facts": ["F"]}],
        },
        {
            "suite_version": "2026.06.v1",
            "as_of_date": "D:20260601120000Z",
            "cases": [{"case_id": "b14", "question": "Q?", "category": "c", "expected_facts": ["F"]}],
        },
    ]
    for idx, bad in enumerate(bad_fixtures):
        p = tmp_path / f"bad_{idx}.json"
        p.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            load_benchmark_suite(p)


async def test_run_eval_suite_anchors_time_sensitive_questions_and_separates_partial_subset_metadata(
    tmp_path: Path,
) -> None:
    import pytest
    from evidentia.evals.runner import build_benchmark_research_topic, run_eval_suite
    from evidentia.storage.database import Database
    from evidentia.storage.trace_store import TraceStore

    # 1. Invalid fixture metadata fails BEFORE pipeline.run is ever called
    bad_path = tmp_path / "bad_pdf_date.json"
    bad_path.write_text(
        json.dumps([
            {
                "case_id": "bad_case",
                "question": "Status?",
                "category": "contested_timeline",
                "ground_truth_version": "2026.06.v1",
                "as_of_date": "D:20260601120000Z",
                "time_sensitive": True,
                "review_policy": "Review semi-annually.",
                "expected_facts": ["Fact"],
            }
        ]),
        encoding="utf-8",
    )

    class _NeverPipeline:
        async def run(self, *_a, **_kw):
            raise AssertionError("pipeline.run must not be called for invalid benchmark metadata")

    with pytest.raises(ValueError, match="strict YYYY-MM-DD"):
        await run_eval_suite(_NeverPipeline(), benchmark_path=bad_path, limit=1, depth="quick")  # type: ignore[arg-type]

    # 2. Mixed v1/v2 envelope fixture run with limit=1:
    #    - Pipeline receives the time-sensitive as_of_date anchor (without leaking expected facts/myths)
    #    - Evaluated suite summary reflects ONLY v1 (2026-05-01), distinct from fixture envelope identity (suite.v2, 2 cases)
    mixed_path = tmp_path / "mixed_versions.json"
    mixed_path.write_text(
        json.dumps({
            "suite_version": "suite.v2",
            "as_of_date": "2026-06-01",
            "cases": [
                {
                    "case_id": "case_coffee_v1",
                    "question": "Does regular coffee consumption improve or harm cardiovascular health?",
                    "category": "contested_nuanced",
                    "ground_truth_version": "v1",
                    "as_of_date": "2026-05-01",
                    "time_sensitive": True,
                    "review_policy": "Review annually against cardiology guidelines.",
                    "expected_facts": ["SECRET_EXPECTED_FACT_DO_NOT_LEAK"],
                    "forbidden_myths": ["SECRET_MYTH_DO_NOT_LEAK"],
                    "expect_contradiction": False,
                },
                {
                    "case_id": "case_battery_v2",
                    "question": "Are solid-state EV batteries commercially mass-produced?",
                    "category": "contested_timeline",
                    "ground_truth_version": "v2",
                    "as_of_date": "2026-06-01",
                    "time_sensitive": True,
                    "review_policy": "Review every 6 months.",
                    "expected_facts": ["Fact v2"],
                    "forbidden_myths": [],
                    "expect_contradiction": False,
                },
            ],
        }),
        encoding="utf-8",
    )

    seen_topics: list[str] = []

    class _MockJudgeLLM(BaseLLMProvider):
        name = "mock-judge"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.0):
            return LLMResponse(
                text=json.dumps({
                    "matched_facts": ["SECRET_EXPECTED_FACT_DO_NOT_LEAK"],
                    "missing_facts": [],
                    "triggered_myths": [],
                    "conflict_topic_matched": False,
                    "matched_conflict_ids": [],
                    "notes": "Graded.",
                }),
                provider=self.name,
                model=self.model,
            )

    store = TraceStore(Database(tmp_path / "partial_eval.db"))
    router = LLMRouter(deep_providers=[_MockJudgeLLM()], min_interval_seconds=0.0, retry_base_delay=0.0)

    class _CapturingPipeline:
        def __init__(self) -> None:
            self.router = router
            self.trace_store = store

        async def run(self, topic, *, depth, use_cache, enable_skeptic):
            seen_topics.append(topic)
            rep = build_demo_report()
            rep.run_id = "run_eval_cap_1"
            rep.evidence_graph.conflicts = []
            return rep

    suite = await run_eval_suite(_CapturingPipeline(), benchmark_path=mixed_path, limit=1, depth="quick")  # type: ignore[arg-type]

    assert len(seen_topics) == 1
    assert "2026-05-01" in seen_topics[0]
    assert "SECRET_EXPECTED_FACT_DO_NOT_LEAK" not in seen_topics[0]
    assert "SECRET_MYTH_DO_NOT_LEAK" not in seen_topics[0]
    assert "Review annually" not in seen_topics[0]

    # Evaluated subset metadata reflects ONLY case 1 (v1 / 2026-05-01), NOT unexecuted v2 / 2026-06-01
    assert suite.benchmark_suite_version == "v1"
    assert suite.benchmark_as_of_date == "2026-05-01"
    assert suite.fixture_suite_version == "suite.v2"
    assert suite.fixture_total_cases == 2
    assert len(suite.results) == 1
    assert suite.results[0].benchmark_version == "v1"
    assert suite.results[0].as_of_date == "2026-05-01"

    # Settled non-time-sensitive case keeps its exact question untouched
    settled = next(c for c in load_benchmarks() if c.case_id == "bench_transformer_2017")
    assert build_benchmark_research_topic(settled) == settled.question


async def test_judge_propagates_benchmark_version_and_historic_evals_stay_readable(tmp_path: Path) -> None:
    from evidentia.evals.judge import evaluate_report_against_case
    from evidentia.models.schemas import EvalSuiteReport
    from evidentia.storage.database import Database
    from evidentia.storage.trace_store import TraceStore

    # 1. Historic unversioned EvalSuiteReport JSON stored in SQLite loads without migration
    historic_payload = {
        "eval_id": "eval_legacy01",
        "created_at": "2026-01-10T10:00:00+00:00",
        "suite_name": "default",
        "average_composite_score": 82.5,
        "average_fact_recall": 0.85,
        "average_citation_integrity": 1.0,
        "contradiction_accuracy": 1.0,
        "results": [
            {
                "case_id": "bench_solid_state_batteries",
                "question": "Historic question?",
                "run_id": "run_old_1",
                "deterministic": {
                    "citation_integrity_rate": 1.0,
                    "section_source_coverage": 1.0,
                    "quote_verification_rate": 0.9,
                    "invalid_citations": [],
                    "uncited_sections": [],
                },
                "fact_recall": 0.85,
                "matched_facts": ["Fact 1"],
                "missing_facts": [],
                "myth_avoidance": 1.0,
                "triggered_myths": [],
                "contradiction_match": True,
                "composite_score": 82.5,
                "judge_notes": "Historic run",
            }
        ],
    }
    historic_suite = EvalSuiteReport.model_validate(historic_payload)
    store = TraceStore(Database(tmp_path / "historic_eval.db"))
    store.save_eval_report(historic_suite)
    loaded = store.list_eval_runs()
    assert len(loaded) == 1
    assert loaded[0].eval_id == "eval_legacy01"
    assert loaded[0].benchmark_suite_version is None
    assert loaded[0].results[0].benchmark_version is None

    # 2. New evaluation against a versioned benchmark passes version/as-of to judge and stores it
    cases = load_benchmarks()
    target_case = next(c for c in cases if c.case_id == "bench_solid_state_batteries")
    captured_prompts: list[str] = []

    class _MockJudgeLLM(BaseLLMProvider):
        name = "mock-judge"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.0):
            captured_prompts.append(user_prompt)
            payload = {
                "matched_facts": target_case.expected_facts,
                "missing_facts": [],
                "triggered_myths": [],
                "conflict_topic_matched": True,
                "matched_conflict_ids": ["K1"],
                "notes": "Verified versioned eval.",
            }
            return LLMResponse(text=json.dumps(payload), provider=self.name, model=self.model)

    router = LLMRouter(deep_providers=[_MockJudgeLLM()], min_interval_seconds=0.0, retry_base_delay=0.0)
    res = await evaluate_report_against_case(router, target_case, build_demo_report())
    assert res.benchmark_version == "2026.06.v1"
    assert res.as_of_date == "2026-06-01"
    assert any("BENCHMARK GROUND-TRUTH VERSION: 2026.06.v1 (as of 2026-06-01)" in p for p in captured_prompts)


def test_demo_fixture_provenance_is_explicit_fixed_timestamp_and_non_live() -> None:
    from evidentia.api.demo_data import (
        DEMO_FIXTURE_AS_OF_DATE,
        DEMO_FIXTURE_CREATED_AT,
        DEMO_FIXTURE_VERSION,
    )
    from evidentia.models.schemas import ResearchReport

    demo1 = build_demo_report()
    demo2 = build_demo_report()

    # Deterministic fixed snapshot timestamp (never pretends it just ran live)
    assert demo1.created_at == DEMO_FIXTURE_CREATED_AT
    assert demo2.created_at == DEMO_FIXTURE_CREATED_AT
    assert [s.timestamp for s in demo1.steps] == [s.timestamp for s in demo2.steps]

    # Explicit synthetic fixture metadata (preserving historical provider IDs for judge tests)
    assert demo1.is_demo_fixture is True
    assert demo1.fixture_version == DEMO_FIXTURE_VERSION
    assert demo1.fixture_as_of_date == DEMO_FIXTURE_AS_OF_DATE
    assert demo1.fixture_notice and "Synthetic example fixture" in demo1.fixture_notice
    assert "Not generated by a live AI" in demo1.fixture_notice
    assert all(st.metadata.get("fixture") is True for st in demo1.steps)

    # Exported Markdown carries explicit Example Fixture disclosure
    assert f"> **Example Fixture (`{DEMO_FIXTURE_VERSION}`, as of `{DEMO_FIXTURE_AS_OF_DATE}`):**" in demo1.markdown
    assert "Synthetic example fixture" in demo1.markdown

    # Legacy real reports without fixture fields continue to deserialize with is_demo_fixture=False
    real_report = ResearchReport.model_validate({
        "run_id": "run_real_001",
        "topic": "Real research run",
        "executive_summary": "Summary [S1].",
    })
    assert real_report.is_demo_fixture is False
    assert real_report.fixture_notice is None
