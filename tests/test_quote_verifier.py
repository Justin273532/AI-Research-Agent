"""Tests for deterministic verbatim quote receipt verification, HTML cleaning, and authority tiers."""

from __future__ import annotations

from evidentia.models.schemas import AuthorityTier
from evidentia.retrieval.base import classify_authority_tier, is_safe_http_url
from evidentia.retrieval.extractor import extract_clean_text_from_html, verify_quote_in_text
from evidentia.retrieval.specialist import build_arxiv_search_query


def test_verify_quote_exact_and_punctuation_normalized() -> None:
    source = (
        "In 2025, researchers demonstrated that “sulfide solid-state cells” "
        "achieved 400 Wh/kg in laboratory prototypes, though dendrite formation persists."
    )
    assert verify_quote_in_text(
        'sulfide solid-state cells achieved 400 Wh/kg in laboratory prototypes',
        source,
    ) is True


def test_verify_quote_rejects_hallucinated_quote() -> None:
    source = "Sulfide solid-state batteries remain in pilot testing with mass parity expected after 2028."
    assert verify_quote_in_text(
        "All consumer cars already shipped with solid-state packs in 2024",
        source,
    ) is False


def test_verify_quote_rejects_negation_flip_number_change_and_scrambled_order() -> None:
    source = (
        "Sulfide solid-state cells achieved 400 Wh/kg in laboratory prototypes "
        "and are not commercially mass-produced in consumer EVs before 2028."
    )
    # Dropping negation "not" must fail
    assert verify_quote_in_text(
        "are commercially mass-produced in consumer EVs before 2028",
        source,
    ) is False
    # Altering numeric figure 400 -> 600 must fail
    assert verify_quote_in_text(
        "Sulfide solid-state cells achieved 600 Wh/kg in laboratory prototypes",
        source,
    ) is False
    # Reversed / scrambled bag-of-words must fail
    assert verify_quote_in_text(
        "prototypes laboratory in kg Wh 400 achieved cells solid-state Sulfide",
        source,
    ) is False


def test_html_extractor_strips_scripts_and_nav() -> None:
    html = """
    <html>
      <head><script>console.log('noise');</script></head>
      <body>
        <nav>Home | Pricing | Login | Careers</nav>
        <article>
          <h1>Transformer Architecture</h1>
          <p>The 2017 paper Attention Is All You Need introduced multi-head self-attention for sequence modeling.</p>
        </article>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    cleaned = extract_clean_text_from_html(html)
    assert "multi-head self-attention" in cleaned
    assert "console.log" not in cleaned
    assert "Pricing" not in cleaned


def test_authority_tier_classification() -> None:
    assert classify_authority_tier("https://arxiv.org/abs/1706.03762", "arxiv") == AuthorityTier.PRIMARY_ACADEMIC
    assert classify_authority_tier("https://docs.python.org/3/whatsnew/3.13.html", "tavily") == AuthorityTier.OFFICIAL_PRIMARY
    assert classify_authority_tier("https://mit.edu/research", "tavily") == AuthorityTier.OFFICIAL_PRIMARY
    assert classify_authority_tier("https://docs.github.com/en/actions", "tavily") == AuthorityTier.OFFICIAL_PRIMARY
    assert classify_authority_tier("https://github.com/randomuser/randomrepo", "tavily") == AuthorityTier.COMMUNITY_OPINION
    assert classify_authority_tier("https://en.wikipedia.org/wiki/CAP_theorem", "wikipedia") == AuthorityTier.ESTABLISHED_MEDIA
    assert classify_authority_tier("https://news.ycombinator.com/item?id=12345", "hackernews") == AuthorityTier.COMMUNITY_OPINION
    assert classify_authority_tier("https://mydocs.spamsite.example/blog", "duckduckgo") == AuthorityTier.GENERAL_WEB
    assert classify_authority_tier("https://random-seo-blog.example/post", "duckduckgo") == AuthorityTier.GENERAL_WEB


def test_safe_http_url_and_arxiv_query_builder() -> None:
    assert is_safe_http_url("https://example.com/a") is True
    assert is_safe_http_url("http://example.com/a") is True
    assert is_safe_http_url("javascript:alert(1)") is False
    assert is_safe_http_url("file:///etc/passwd") is False

    q = build_arxiv_search_query("Are solid-state EV batteries commercially viable in 2026?")
    assert "AND" in q
    assert "all:solid-state" in q
    assert "?" not in q
