"""Tests for deterministic verbatim quote receipt verification, HTML cleaning, and authority tiers."""

from __future__ import annotations

import json
from pathlib import Path

from evidentia.engine.claim_extractor import extract_claims_for_source
from evidentia.llm.base import BaseLLMProvider, LLMResponse
from evidentia.llm.router import LLMRouter
from evidentia.models.schemas import AuthorityTier, SourceDocument
from evidentia.retrieval.base import classify_authority_tier, is_safe_http_url
from evidentia.retrieval.extractor import (
    _receipt_tokens,
    extract_clean_text_from_html,
    find_ungrounded_numbers,
    verify_quote_in_text,
)
from evidentia.retrieval.specialist import build_arxiv_search_query

_SHARED_NUMERIC_FIXTURES = Path(__file__).parent / "fixtures" / "numeric_receipt_fixtures.json"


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


def test_verify_quote_requires_whole_token_span() -> None:
    assert not verify_quote_in_text("the rate was 50", "the rate was 500")
    assert not verify_quote_in_text("rate increased significantly", "birthrate increased significantly")
    assert verify_quote_in_text("the rate was 50", "At trial end, the rate was 50.")


def test_verify_quote_preserves_numeric_punctuation() -> None:
    for figure in (
        "50.1", "50,1", "50,000", "50.000", "50 000", "50’000",
        "-50", "−50", "+50", "- 50", "50%", "50 %", "50+", "50‰",
    ):
        assert not verify_quote_in_text("the rate was 50", f"The rate was {figure}.")
        assert verify_quote_in_text(f"the rate was {figure}", f"“THE RATE WAS {figure}.”")
    assert not verify_quote_in_text("the rate was -50", "The rate was 50.")
    assert not verify_quote_in_text("the rate was 50.1", "The rate was 50.2.")
    assert not verify_quote_in_text("the rate was 50", "The rate was .50.")


def test_verify_quote_rejects_semantic_substitution() -> None:
    source = "The total energy production increased significantly during the observation period."
    quote = "The total energy production decreased significantly during the observation period."
    assert not verify_quote_in_text(quote, source)
    assert verify_quote_in_text(source, source)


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


def test_authority_tier_does_not_trust_arbitrary_documentation_prefixes() -> None:
    for prefix in ("docs", "developer", "documentation", "spec", "standards"):
        assert classify_authority_tier(
            f"https://{prefix}.example.com/article", "duckduckgo"
        ) == AuthorityTier.GENERAL_WEB


def test_safe_http_url_and_arxiv_query_builder() -> None:
    assert is_safe_http_url("https://example.com/a") is True
    assert is_safe_http_url("http://example.com/a") is True
    assert is_safe_http_url("javascript:alert(1)") is False
    assert is_safe_http_url("file:///etc/passwd") is False

    q = build_arxiv_search_query("Are solid-state EV batteries commercially viable in 2026?")
    assert "AND" in q
    assert "all:solid-state" in q
    assert "?" not in q


def test_shared_numeric_receipt_fixtures_backend_parity() -> None:
    fixtures = json.loads(_SHARED_NUMERIC_FIXTURES.read_text(encoding="utf-8"))

    for case in fixtures["tokenization_cases"]:
        assert _receipt_tokens(case["text"]) == case["expected_tokens"], case["name"]

    for case in fixtures["receipt_cases"]:
        matched = verify_quote_in_text(case["quote"], case["source"])
        assert matched is case["expected_match"], case
        ungrounded = find_ungrounded_numbers(case["quote"], case["source"])
        assert ungrounded == case["expected_ungrounded"], case


async def test_claim_extractor_rejects_partial_numeric_statements_and_allows_iso_pub_year() -> None:
    class _FixedClaimsLLM(BaseLLMProvider):
        name = "mock-fast"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2):
            payload = {
                "claims": [
                    {
                        "statement": "The reported rate was 50.",
                        "verbatim_quote": "The reported rate was 50–100 with a pass rate of 50/100 at $50 per unit.",
                        "topic_cluster": "Metrics",
                        "confidence": 0.9,
                    },
                    {
                        "statement": "In 2025, the reported rate was 50–100 at $50 per unit.",
                        "verbatim_quote": "The reported rate was 50–100 with a pass rate of 50/100 at $50 per unit.",
                        "topic_cluster": "Metrics",
                        "confidence": 0.9,
                    },
                ]
            }
            return LLMResponse(text=json.dumps(payload), provider=self.name, model=self.model)

    source = SourceDocument(
        source_id="S1",
        url="https://example.org/metrics",
        title="Lab Evaluation",
        domain="example.org",
        provider="tavily",
        authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
        published_date="2025-03-04",
        date_provenance="published",
        full_text="The reported rate was 50–100 with a pass rate of 50/100 at $50 per unit in benchmark trials.",
    )
    router = LLMRouter(fast_providers=[_FixedClaimsLLM()], min_interval_seconds=0.0, retry_base_delay=0.0)
    claims, _ = await extract_claims_for_source(router, "Lab metrics", source, ["Metrics"])
    assert len(claims) == 2
    # Claim 1 reduces range/ratio/currency to bare 50 -> must be rejected as ungrounded
    assert claims[0].quote_verified is False
    assert "50" in claims[0].verification_note
    # Claim 2 retains exact 50–100 and $50 and cites ISO publication year 2025 -> verified
    assert claims[1].quote_verified is True
    assert claims[1].verification_note == ""
    assert claims[1].receipt_source == "full_text"


async def test_claim_extractor_records_full_text_excerpt_and_none_provenance() -> None:
    from evidentia.models.schemas import AtomicClaim

    class _ProvenanceLLM(BaseLLMProvider):
        name = "mock-fast"
        model = "v1"

        def __init__(self, claims_list: list[dict]) -> None:
            self._claims_list = claims_list

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2):
            return LLMResponse(
                text=json.dumps({"claims": self._claims_list}),
                provider=self.name,
                model=self.model,
            )

    # 1. Source with differing full_text and excerpt
    mixed_source = SourceDocument(
        source_id="S1",
        url="https://example.org/battery-study",
        title="Battery Pilot Study",
        domain="example.org",
        provider="tavily",
        authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
        published_date="2025-05-01",
        full_text=(
            "Full page body reports laboratory cells achieved 900 cycles at 400 Wh/kg "
            "under controlled room-temperature cycling conditions."
        ),
        excerpt=(
            "Search snippet highlights pilot pack costs fell below $75/kWh in independent "
            "manufacturing audits during Q1."
        ),
    )
    mixed_llm = _ProvenanceLLM(
        [
            {
                "statement": "Laboratory cells achieved 900 cycles at 400 Wh/kg.",
                "verbatim_quote": "laboratory cells achieved 900 cycles at 400 Wh/kg under controlled room-temperature cycling",
                "topic_cluster": "Performance",
                "confidence": 0.9,
            },
            {
                "statement": "Pilot pack costs fell below $75/kWh in manufacturing audits.",
                "verbatim_quote": "pilot pack costs fell below $75/kWh in independent manufacturing audits",
                "topic_cluster": "Cost",
                "confidence": 0.85,
            },
            {
                # Quote is excerpt-only, but statement sneaks in 900 from full_text (absent from excerpt!)
                "statement": "Pilot pack costs fell below $75/kWh over 900 cycles.",
                "verbatim_quote": "pilot pack costs fell below $75/kWh in independent manufacturing audits",
                "topic_cluster": "Cost",
                "confidence": 0.85,
            },
            {
                "statement": "All EVs shipped with solid-state packs in 2024.",
                "verbatim_quote": "all EVs already shipped with solid-state packs globally in 2024",
                "topic_cluster": "Timeline",
                "confidence": 0.8,
            },
        ]
    )
    mixed_claims, _ = await extract_claims_for_source(
        LLMRouter(fast_providers=[mixed_llm], min_interval_seconds=0.0, retry_base_delay=0.0),
        "Battery study",
        mixed_source,
        ["Performance", "Cost"],
    )
    assert len(mixed_claims) == 4
    assert mixed_claims[0].quote_verified is True
    assert mixed_claims[0].receipt_source == "full_text"
    assert mixed_claims[1].quote_verified is True
    assert mixed_claims[1].receipt_source == "excerpt"
    assert mixed_claims[2].quote_verified is False
    assert mixed_claims[2].receipt_source == "none"
    assert "900" in mixed_claims[2].verification_note
    assert mixed_claims[3].quote_verified is False
    assert mixed_claims[3].receipt_source == "none"

    # 2. Excerpt-only source (empty full_text) MUST record receipt_source="excerpt", never "full_text"
    excerpt_only_source = SourceDocument(
        source_id="S2",
        url="https://example.org/snippet-only",
        title="Snippet Only",
        domain="example.org",
        provider="duckduckgo",
        authority_tier=AuthorityTier.ESTABLISHED_MEDIA,
        full_text="",
        excerpt="Independent tests confirmed thermal stability up to 120 C in sulfide electrolyte samples.",
    )
    excerpt_llm = _ProvenanceLLM(
        [
            {
                "statement": "Independent tests confirmed thermal stability up to 120 C.",
                "verbatim_quote": "Independent tests confirmed thermal stability up to 120 C in sulfide electrolyte samples",
                "topic_cluster": "Safety",
                "confidence": 0.85,
            }
        ]
    )
    ex_claims, _ = await extract_claims_for_source(
        LLMRouter(fast_providers=[excerpt_llm], min_interval_seconds=0.0, retry_base_delay=0.0),
        "Safety",
        excerpt_only_source,
        ["Safety"],
    )
    assert len(ex_claims) == 1
    assert ex_claims[0].quote_verified is True
    assert ex_claims[0].receipt_source == "excerpt"

    # 3. Short (<40 char) full_text falls back to excerpt input -> must NOT falsely upgrade to full_text
    short_full_source = SourceDocument(
        source_id="S3",
        url="https://example.org/short-full",
        title="Short Full Text",
        domain="example.org",
        provider="duckduckgo",
        authority_tier=AuthorityTier.GENERAL_WEB,
        full_text="Thermal stability up to 120 C.",
        excerpt="Independent tests confirmed thermal stability up to 120 C in sulfide electrolyte samples.",
    )
    short_claims, _ = await extract_claims_for_source(
        LLMRouter(fast_providers=[excerpt_llm], min_interval_seconds=0.0, retry_base_delay=0.0),
        "Safety",
        short_full_source,
        ["Safety"],
    )
    assert len(short_claims) == 1
    assert short_claims[0].quote_verified is True
    assert short_claims[0].receipt_source == "excerpt"

    # 4. Legacy persisted AtomicClaim without receipt_source deserializes cleanly with None
    legacy = AtomicClaim.model_validate(
        {
            "claim_id": "C1",
            "source_id": "S1",
            "statement": "Legacy claim.",
            "verbatim_quote": "Legacy verbatim quote text.",
            "quote_verified": True,
        }
    )
    assert legacy.receipt_source is None


async def test_failed_fetch_hydration_to_extraction_keeps_excerpt_only_provenance(
    tmp_path: Path, monkeypatch
) -> None:
    from evidentia.models.schemas import SearchResult
    from evidentia.retrieval.extractor import FetchedPage
    from evidentia.retrieval.manager import RetrievalManager
    from evidentia.storage.cache import ResearchCache
    from evidentia.storage.database import Database

    long_snippet = (
        "Search summary context explaining pilot solid-state battery testing across multiple sites "
        + ("background measurement details " * 14)
        + "and independent audit confirmed pack costs fell below $75/kWh in Q1 trials."
    )
    assert len(long_snippet) > 450

    async def _failed_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        return FetchedPage()

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _failed_fetch)

    db = Database(tmp_path / "hydration_fallback.db")
    cache = ResearchCache(db, ttl_hours=24)
    manager = RetrievalManager(cache=cache, connectors={})

    hit = SearchResult(
        title="Audit Summary",
        url="https://example.org/paywalled-audit",
        snippet=long_snippet,
        provider="duckduckgo",
    )
    docs, cache_hits = await manager.hydrate_sources([hit], max_sources=2, use_cache=True)
    assert cache_hits == 0
    assert len(docs) == 1
    doc = docs[0]
    # Failed page fetch must leave full_text empty, keep full snippet in excerpt, and skip page cache
    assert doc.full_text == ""
    assert doc.excerpt == long_snippet
    assert doc.word_count == len(long_snippet.split())
    assert cache.get_page(hit.url) is None

    class _SnippetClaimLLM(BaseLLMProvider):
        name = "mock-fast"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2):
            payload = {
                "claims": [
                    {
                        "statement": "Independent audit confirmed pack costs fell below $75/kWh.",
                        "verbatim_quote": "independent audit confirmed pack costs fell below $75/kWh in Q1 trials",
                        "topic_cluster": "Cost",
                        "confidence": 0.85,
                    }
                ]
            }
            return LLMResponse(text=json.dumps(payload), provider=self.name, model=self.model)

    claims, _ = await extract_claims_for_source(
        LLMRouter(fast_providers=[_SnippetClaimLLM()], min_interval_seconds=0.0, retry_base_delay=0.0),
        "Battery cost audit",
        doc,
        ["Cost"],
    )
    assert len(claims) == 1
    assert claims[0].quote_verified is True
    assert claims[0].receipt_source == "excerpt"

    # Successful page fetch records full_text provenance cleanly
    full_page_text = (
        long_snippet
        + " Full article text adds laboratory cells achieved 400 Wh/kg in controlled testing."
    )

    async def _ok_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        return FetchedPage(text=full_page_text, published_date="2025-06-01", content_kind="html")

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _ok_fetch)
    ok_hit = SearchResult(
        title="Full Audit",
        url="https://example.org/open-audit",
        snippet=long_snippet,
        provider="duckduckgo",
    )
    ok_docs, _ = await manager.hydrate_sources([ok_hit], max_sources=2, use_cache=True)
    assert ok_docs[0].full_text == full_page_text
    ok_claims, _ = await extract_claims_for_source(
        LLMRouter(fast_providers=[_SnippetClaimLLM()], min_interval_seconds=0.0, retry_base_delay=0.0),
        "Battery cost audit",
        ok_docs[0],
        ["Cost"],
    )
    assert ok_claims[0].quote_verified is True
    assert ok_claims[0].receipt_source == "full_text"
