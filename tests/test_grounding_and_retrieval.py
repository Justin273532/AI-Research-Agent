"""Regression tests for citation sanitizing, hit ranking, passage selection, and grounding checks."""

from __future__ import annotations

from evidentia.engine.synthesizer import sanitize_inline_citations
from evidentia.models.schemas import SearchResult
from evidentia.retrieval.extractor import (
    extract_published_date,
    find_ungrounded_numbers,
    normalize_date,
)
from evidentia.retrieval.manager import rank_search_hits
from evidentia.retrieval.passages import select_relevant_passages


def _hit(url: str, provider: str = "duckduckgo") -> SearchResult:
    return SearchResult(title=url, url=url, provider=provider)


def test_sanitize_inline_citations_drops_unknown_sources_and_normalizes_groups() -> None:
    valid = {"S1", "S2", "S3"}
    text = "Batteries improved [S1, S9]. Costs fell [S7]. Both agree [S2][S3]; see also [S3; S3]."
    cleaned, removed = sanitize_inline_citations(text, valid)
    assert cleaned == "Batteries improved [S1]. Costs fell. Both agree [S2][S3]; see also [S3]."
    assert sorted(removed) == ["S7", "S9"]


def test_sanitize_inline_citations_leaves_non_citation_brackets_alone() -> None:
    cleaned, removed = sanitize_inline_citations("A list [a, b] and [S1].", {"S1"})
    assert cleaned == "A list [a, b] and [S1]."
    assert removed == []


def test_rank_search_hits_round_robins_queries_independent_of_completion_order() -> None:
    fast_query = [_hit("https://a.com/1"), _hit("https://a.com/2"), _hit("https://a.com/3")]
    slow_query = [_hit("https://b.com/1"), _hit("https://c.com/1")]
    ranked = rank_search_hits([fast_query, slow_query])
    assert [h.url for h in ranked[:4]] == [
        "https://a.com/1",
        "https://b.com/1",
        "https://a.com/2",
        "https://c.com/1",
    ]


def test_rank_search_hits_skips_malformed_url() -> None:
    valid = _hit("https://example.com/article")
    assert rank_search_hits([[_hit("https://["), valid]]) == [valid]


def test_rank_search_hits_defers_over_represented_domains() -> None:
    group = [_hit(f"https://en.wikipedia.org/wiki/{i}") for i in range(4)] + [_hit("https://nature.com/x")]
    ranked = rank_search_hits([group], max_per_domain=2)
    assert ranked[2].url == "https://nature.com/x"
    assert len(ranked) == 5


def test_select_relevant_passages_keeps_lead_and_relevant_text_beyond_cutoff() -> None:
    lead = "Battery Industry Weekly. Subscribe for updates and newsletters."
    filler = "\n".join(f"Unrelated paragraph {i} about gardening tips and cooking recipes." for i in range(150))
    relevant = "Solid-state electrolytes reached 400 Wh/kg energy density in sulfide cell prototypes."
    text = f"{lead}\n{filler}\n{relevant}"
    assert len(text) > 5500
    selected = select_relevant_passages(text, "solid-state battery energy density electrolytes", max_chars=1500)
    assert selected.startswith("Battery Industry Weekly")
    assert "400 Wh/kg" in selected
    assert len(selected) <= 1500


def test_select_relevant_passages_returns_short_text_unchanged() -> None:
    assert select_relevant_passages("short text", "anything") == "short text"


def test_find_ungrounded_numbers_flags_changed_figures_only() -> None:
    quote = "Sulfide cells exceeded 400 Wh/kg in controlled laboratory prototypes."
    assert find_ungrounded_numbers("Sulfide cells exceeded 400 Wh/kg.", quote) == []
    assert find_ungrounded_numbers("Sulfide cells exceeded 500 Wh/kg.", quote) == ["500"]
    assert find_ungrounded_numbers("Sulfide cells are promising.", quote) == []


def test_extract_published_date_from_meta_json_ld_and_time_tags() -> None:
    meta = '<html><head><meta property="article:published_time" content="2025-03-04T10:00:00Z"></head></html>'
    json_ld = (
        '<html><head><script type="application/ld+json">'
        '{"@type": "NewsArticle", "datePublished": "2024-11-20"}</script></head></html>'
    )
    time_tag = '<html><body><time datetime="2023-07-01">July 1</time></body></html>'
    assert extract_published_date(meta) == "2025-03-04"
    assert extract_published_date(json_ld) == "2024-11-20"
    assert extract_published_date(time_tag) == "2023-07-01"
    assert extract_published_date("<html><body>No date</body></html>") is None


def test_normalize_date_rejects_implausible_values() -> None:
    assert normalize_date("2024/02/09") == "2024-02-09"
    assert normalize_date("D:20230115093000Z") == "2023-01-15"
    assert normalize_date("1850-01-01") is None
    assert normalize_date("not a date") is None


def test_find_ungrounded_numbers_preserves_numeric_punctuation() -> None:
    for different_figure in ("50.1", "50,000", "50 000", "-50", "+50", "50%"):
        assert find_ungrounded_numbers("the rate was 50", f"the rate was {different_figure}") == ["50"]
        assert find_ungrounded_numbers(f"the rate was {different_figure}", "the rate was 50") == [different_figure]
        assert find_ungrounded_numbers(
            f"the rate was {different_figure}", f"the rate was {different_figure}"
        ) == []
