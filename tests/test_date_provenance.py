"""Offline regression tests for calendar date validation, provenance, and cache persistence (M2-05)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import types
import pytest

from evidentia.engine.claim_extractor import extract_claims_for_source
from evidentia.engine.synthesizer import render_report_markdown
from evidentia.llm.base import BaseLLMProvider, LLMResponse, TaskRole
from evidentia.llm.router import LLMRouter
from evidentia.models.schemas import (
    AuthorityTier,
    EvidenceGraph,
    ReportSection,
    ResearchReport,
    RunMetrics,
    SearchResult,
    SourceDocument,
)
from evidentia.retrieval.extractor import (
    ExtractedDate,
    FetchedPage,
    MIN_SUPPORTED_DATE_YEAR,
    extract_date_metadata,
    extract_pdf_content,
    extract_published_date,
    normalize_date,
    select_preferred_date,
)
from evidentia.retrieval.manager import RetrievalManager
from evidentia.retrieval.specialist import ArxivConnector, HackerNewsConnector
from evidentia.retrieval.web_search import TavilyConnector
from evidentia.storage.cache import ResearchCache, make_page_cache_key
from evidentia.storage.database import Database


FIXED_NOW = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "raw_date",
    [
        "2025-02-31",
        "2023-02-29",
        "1900-02-29",  # century non-leap year
        "2025-04-31",
        "2025-06-31",
        "2025-09-31",
        "2025-11-31",
        "2025-00-10",
        "2025-13-01",
        "2025-01-00",
        "2025-01-32",
        "2025-02-31T10:00:00Z",
        "2025-03-04T25:00:00Z",
        "2025-03-04T12:99:00Z",
        "2025-03-04T12:00:00+25:00",
        "2025-02-123",
        "12025-02-10",
        "2025-02/10",
        "2025.02.10.4",
        "D:20230229093000Z",
        "D:20250231",
        "D:2025023",
        "D:20250101999999Z",
        "Wed, 29 Feb 2023 10:00:00 GMT",
        "Mon, 31 Feb 2025 10:00:00 GMT",
        "29 Feb 1900 00:00:00 GMT",
        "1899-12-31",
        "1850-01-01",
        "2028-01-01",  # beyond FIXED_NOW.year + 1 (2027)
        "not a date",
        "yesterday",
        "",
        None,
    ],
)
def test_normalize_date_rejects_impossible_malformed_and_out_of_range_dates(raw_date: str | None) -> None:
    assert normalize_date(raw_date, now=FIXED_NOW) is None


@pytest.mark.parametrize(
    ("raw_date", "expected"),
    [
        ("2024-02-29", "2024-02-29"),
        ("2000-02-29", "2000-02-29"),
        ("1904-02-29", "1904-02-29"),
        ("1900-01-01", "1900-01-01"),
        ("1950-06-15", "1950-06-15"),
        ("1989-12-31", "1989-12-31"),
        ("1950-06", "1950-06"),
        ("2024/2/9", "2024-02-09"),
        ("2025-03-04T10:00:00+00", "2025-03-04"),
        ("2025-03-04T23:30:00+02:00", "2025-03-04"),
        ("2027-12-31", "2027-12-31"),
        ("D:20240229093000+02'30'", "2024-02-29"),
        ("D:19500615", "1950-06-15"),
        ("D:202402", "2024-02"),
        ("Thu, 29 Feb 2024 12:00:00 +0000", "2024-02-29"),
        ("15 Jun 1950 00:00:00 GMT", "1950-06-15"),
    ],
)
def test_normalize_date_accepts_valid_leap_and_supported_historical_dates(
    raw_date: str, expected: str
) -> None:
    assert MIN_SUPPORTED_DATE_YEAR == 1900
    assert normalize_date(raw_date, now=FIXED_NOW) == expected


def test_html_date_extraction_retains_provenance_and_prefers_published_over_modified() -> None:
    # 1. Explicit modified meta + JSON-LD datePublished -> JSON-LD published wins over modified meta
    html_mixed = """
    <html><head>
      <meta property="article:modified_time" content="2025-10-01T00:00:00Z">
      <meta name="date" content="2025-09-01">
      <script type="application/ld+json">
        {"@type": "NewsArticle", "dateModified": "2025-10-02", "datePublished": "2024-02-29"}
      </script>
    </head></html>
    """
    assert extract_date_metadata(html_mixed, now=FIXED_NOW) == ExtractedDate("2024-02-29", "published")

    # 2. Invalid article:published_time + valid article:modified_time -> modified provenance, NEVER published
    html_invalid_pub = """
    <html><head>
      <meta property="article:published_time" content="2025-02-31T10:00:00Z">
      <meta property="article:modified_time" content="2025-03-05T12:00:00Z">
    </head></html>
    """
    assert extract_date_metadata(html_invalid_pub, now=FIXED_NOW) == ExtractedDate("2025-03-05", "modified")

    # 3. Invalid article:published_time alone -> unknown, None (no raw or YYYY-MM fallback)
    html_only_invalid = """
    <html><head>
      <meta property="article:published_time" content="2023-02-29">
    </head></html>
    """
    assert extract_date_metadata(html_only_invalid, now=FIXED_NOW) == ExtractedDate(None, "unknown")
    assert extract_published_date(html_only_invalid) is None

    # 4. JSON-LD dateCreated alone -> created provenance, NOT published
    html_created = """
    <html><head>
      <script type="application/ld+json">{"@type": "CreativeWork", "dateCreated": "1950-06-15"}</script>
    </head></html>
    """
    assert extract_date_metadata(html_created, now=FIXED_NOW) == ExtractedDate("1950-06-15", "created")

    # 5. Unqualified <time datetime> -> unknown provenance (valid date retained without asserting published)
    html_time = '<html><body><time datetime="2023-07-01">July 1</time></body></html>'
    assert extract_date_metadata(html_time, now=FIXED_NOW) == ExtractedDate("2023-07-01", "unknown")

    # 6. Explicit <time itemprop="dateModified"> -> modified provenance
    html_time_mod = '<html><body><time itemprop="dateModified" datetime="2025-04-10">Updated</time></body></html>'
    assert extract_date_metadata(html_time_mod, now=FIXED_NOW) == ExtractedDate("2025-04-10", "modified")


def test_pdf_date_extraction_preserves_created_and_modified_provenance(monkeypatch) -> None:
    import pypdf

    class _FakePage:
        def extract_text(self) -> str:
            return "Archival technical report text covering early solid-state physics experiments."

    class _FakeReader:
        is_encrypted = False
        pages = [_FakePage()]

        def __init__(self, _bio) -> None:
            self.metadata = self._meta

    # Case 1: Valid /CreationDate -> provenance="created" (never "published")
    _FakeReader._meta = {"/CreationDate": "D:19500615100000Z"}
    monkeypatch.setattr(pypdf, "PdfReader", _FakeReader)
    text, extracted = extract_pdf_content(b"%PDF-1.4 fake")
    assert "Archival technical report" in text
    assert extracted == ExtractedDate("1950-06-15", "created")

    # Case 2: Invalid /CreationDate + valid /ModDate -> provenance="modified"
    _FakeReader._meta = {"/CreationDate": "D:20230229093000Z", "/ModDate": "D:20240229093000Z"}
    _, extracted_mod = extract_pdf_content(b"%PDF-1.4 fake")
    assert extracted_mod == ExtractedDate("2024-02-29", "modified")

    # Case 3: Only impossible /CreationDate -> (None, "unknown")
    _FakeReader._meta = {"/CreationDate": "D:20250231093000Z"}
    _, extracted_bad = extract_pdf_content(b"%PDF-1.4 fake")
    assert extracted_bad == ExtractedDate(None, "unknown")


def test_select_preferred_date_enforces_provenance_order_and_rejects_invalid() -> None:
    assert select_preferred_date(
        [("2025-02-31", "published"), ("2025-04-01", "created"), ("2024-11-15", "published")],
        now=FIXED_NOW,
    ) == ExtractedDate("2024-11-15", "published")
    assert select_preferred_date(
        [("2025-02-31", "published"), ("yesterday", "modified")],
        now=FIXED_NOW,
    ) == ExtractedDate(None, "unknown")


async def test_connectors_validate_dates_and_label_provenance(monkeypatch) -> None:
    import httpx

    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>https://arxiv.org/abs/1950.00001</id>
        <title>Historical Paper</title>
        <summary>Valid historical publication date.</summary>
        <published>1950-06-15T00:00:00Z</published>
      </entry>
      <entry>
        <id>https://arxiv.org/abs/2502.00002</id>
        <title>Corrupt Date Paper</title>
        <summary>Impossible publication date should become unknown.</summary>
        <published>2025-02-31T00:00:00Z</published>
      </entry>
    </feed>
    """

    class _MockResp:
        status_code = 200

        def __init__(self, text: str = "", json_data: object = None) -> None:
            self.text = text
            self._json_data = json_data

        def raise_for_status(self) -> None:
            return None

        def json(self):
            return self._json_data

    class _MockClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str, params=None):
            if "arxiv.org" in url:
                return _MockResp(text=arxiv_xml)
            if "hn.algolia.com" in url and (params or {}).get("tags") == "story":
                return _MockResp(
                    json_data={
                        "hits": [
                            {
                                "objectID": "123",
                                "title": "Ask HN: Battery Discussion",
                                "url": "",
                                "story_text": "How are solid-state electrolytes holding up in production?",
                                "created_at": "2025-04-01T12:00:00Z",
                                "points": 80,
                                "num_comments": 5,
                            },
                            {
                                "objectID": "124",
                                "title": "Editorialized HN Link Title",
                                "url": "https://example.org/article",
                                "story_text": "",
                                "created_at": "2025-04-02T12:00:00Z",
                                "points": 40,
                                "num_comments": 0,
                            },
                        ]
                    }
                )
            return _MockResp(json_data={"hits": []})

        async def post(self, url: str, json=None):
            return _MockResp(
                json_data={
                    "results": [
                        {
                            "title": "Valid Leap Result",
                            "url": "https://example.org/leap",
                            "content": "Leap day publication.",
                            "published_date": "2024-02-29",
                        },
                        {
                            "title": "Invalid Date Result",
                            "url": "https://example.org/bad",
                            "content": "Impossible date must be dropped.",
                            "published_date": "2025-02-31",
                        },
                    ]
                }
            )

    monkeypatch.setattr(httpx, "AsyncClient", _MockClient)

    arxiv_hits = await ArxivConnector().search("physics", max_results=2)
    assert arxiv_hits[0].published_date == "1950-06-15"
    assert arxiv_hits[0].date_provenance == "published"
    assert arxiv_hits[1].published_date is None
    assert arxiv_hits[1].date_provenance == "unknown"

    hn_hits = await HackerNewsConnector().search("battery", max_results=2)
    assert hn_hits[0].url == "https://news.ycombinator.com/item?id=123"
    assert hn_hits[0].published_date == "2025-04-01"
    assert hn_hits[0].date_provenance == "created"
    assert hn_hits[1].url == "https://example.org/article"
    assert hn_hits[1].published_date is None
    assert hn_hits[1].date_provenance == "unknown"

    tavily_hits = await TavilyConnector("fake-key").search("leap", max_results=2)
    assert tavily_hits[0].published_date == "2024-02-29"
    assert tavily_hits[0].date_provenance == "published"
    assert tavily_hits[1].published_date is None
    assert tavily_hits[1].date_provenance == "unknown"


async def test_hydration_rejects_invalid_raw_date_and_persists_provenance_in_cache(
    tmp_path: Path, monkeypatch
) -> None:
    db = Database(tmp_path / "date_prov.db")
    cache = ResearchCache(db, ttl_hours=24)
    manager = RetrievalManager(cache=cache, connectors={})

    pages = {
        "https://example.org/invalid-date": FetchedPage(
            text="A complete article body with enough words to pass extraction thresholds cleanly.",
            published_date=None,
            date_provenance="unknown",
        ),
        "https://example.org/modified-only": FetchedPage(
            text="Another full article body that only declares an article modified timestamp in metadata.",
            published_date="2025-03-05",
            date_provenance="modified",
        ),
        "https://example.org/hn-linked": FetchedPage(
            text="Original technical post with an explicit publication timestamp in its HTML meta tags.",
            published_date="2024-11-15",
            date_provenance="published",
        ),
    }

    async def _fake_fetch(url: str, timeout: float = 12.0) -> FetchedPage:
        return pages[url]

    monkeypatch.setattr("evidentia.retrieval.manager.fetch_and_extract_page", _fake_fetch)

    hits = [
        # Invalid raw hit date MUST NOT leak into SourceDocument or cache
        SearchResult(
            title="Bad Date Hit",
            url="https://example.org/invalid-date",
            snippet="short",
            provider="tavily",
            published_date="2025-02-31",
            date_provenance="published",
        ),
        # Modified-only page must retain "modified" provenance across cache persistence
        SearchResult(
            title="Modified Only",
            url="https://example.org/modified-only",
            snippet="short",
            provider="duckduckgo",
            published_date=None,
        ),
        # HN created date upgraded by fetched article's explicit published date
        SearchResult(
            title="HN Linked Post",
            url="https://example.org/hn-linked",
            snippet="short",
            provider="hackernews",
            published_date="2025-04-01",
            date_provenance="created",
        ),
    ]

    docs_first, hits_first = await manager.hydrate_sources(hits, max_sources=5, use_cache=True)
    assert hits_first == 0
    by_url = {d.url: d for d in docs_first}

    assert by_url["https://example.org/invalid-date"].published_date is None
    assert by_url["https://example.org/invalid-date"].date_provenance == "unknown"

    assert by_url["https://example.org/modified-only"].published_date == "2025-03-05"
    assert by_url["https://example.org/modified-only"].date_provenance == "modified"

    assert by_url["https://example.org/hn-linked"].published_date == "2024-11-15"
    assert by_url["https://example.org/hn-linked"].date_provenance == "published"

    # Second hydration must read from cache and preserve exact provenance for all three URLs
    docs_second, hits_second = await manager.hydrate_sources(hits, max_sources=5, use_cache=True)
    assert hits_second == 3
    by_url_cached = {d.url: d for d in docs_second}
    assert by_url_cached["https://example.org/invalid-date"].published_date is None
    assert by_url_cached["https://example.org/invalid-date"].date_provenance == "unknown"
    assert by_url_cached["https://example.org/modified-only"].published_date == "2025-03-05"
    assert by_url_cached["https://example.org/modified-only"].date_provenance == "modified"
    assert by_url_cached["https://example.org/hn-linked"].published_date == "2024-11-15"
    assert by_url_cached["https://example.org/hn-linked"].date_provenance == "published"


def test_page_cache_revalidates_legacy_rows_and_cascades_meta_cleanup(tmp_path: Path) -> None:
    db = Database(tmp_path / "legacy_dates.db")
    cache = ResearchCache(db, ttl_hours=24, clock=lambda: FIXED_NOW, auto_prune=False)

    future = (FIXED_NOW + timedelta(hours=12)).isoformat()
    created = (FIXED_NOW - timedelta(hours=1)).isoformat()
    bad_url = "https://example.org/legacy-bad"
    good_url = "https://example.org/legacy-good"

    # Insert pre-M2-05 rows directly into page_cache WITHOUT page_cache_meta rows
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO page_cache VALUES (?, 'Legacy Bad', 'example.org', ?, ?, 'Long enough body text for testing.', 6, ?, ?, 0)",
            (make_page_cache_key(bad_url), AuthorityTier.GENERAL_WEB.value, "2025-02-31", created, future),
        )
        conn.execute(
            "INSERT INTO page_cache VALUES (?, 'Legacy Good', 'example.org', ?, ?, 'Long enough body text for testing.', 6, ?, ?, 0)",
            (make_page_cache_key(good_url), AuthorityTier.GENERAL_WEB.value, "2025-03-04", created, future),
        )

    # Invalid legacy date is rejected on read; valid legacy date stays "unknown" (never falsely "published")
    bad_row = cache.get_page(bad_url)
    assert bad_row is not None
    assert bad_row["published_date"] is None
    assert bad_row["date_provenance"] == "unknown"

    good_row = cache.get_page(good_url)
    assert good_row is not None
    assert good_row["published_date"] == "2025-03-04"
    assert good_row["date_provenance"] == "unknown"

    # New cache write stores provenance in page_cache_meta and cascade-deletes when pruned
    mod_url = "https://example.org/new-mod"
    cache.set_page(
        url=mod_url,
        title="Mod Page",
        domain="example.org",
        authority_tier=AuthorityTier.GENERAL_WEB,
        cleaned_text="Full text body for modification provenance persistence test.",
        published_date="2025-03-05",
        date_provenance="modified",
        ttl_hours=1,
    )
    assert cache.get_page(mod_url)["date_provenance"] == "modified"
    with db.connect() as conn:
        meta_count = conn.execute("SELECT COUNT(*) FROM page_cache_meta").fetchone()[0]
    assert meta_count == 1

    cache.clear(expired_only=False)
    with db.connect() as conn:
        meta_count_after = conn.execute("SELECT COUNT(*) FROM page_cache_meta").fetchone()[0]
    assert meta_count_after == 0


async def test_claim_extractor_and_markdown_export_do_not_mislabel_modified_or_invalid_dates() -> None:
    captured_prompts: list[str] = []

    class _CaptureProvider(BaseLLMProvider):
        name = "fake-extract"
        model = "fake-model"

        async def generate(self, system_prompt, user_prompt, *, temperature=0.2, json_mode=False, max_tokens=2048):
            captured_prompts.append(user_prompt)
            return LLMResponse(
                text=(
                    '{"claims": [{"statement": "Modified page confirmed 400 Wh/kg prototype cells.", '
                    '"verbatim_quote": "laboratory prototypes reached 400 Wh/kg under controlled testing", '
                    '"topic_cluster": "Performance", "confidence": 0.9}]}'
                ),
                provider=self.name,
                model=self.model,
            )

    router = LLMRouter(fast_providers=[_CaptureProvider()], min_interval_seconds=0.0)
    source = SourceDocument(
        source_id="S1",
        url="https://example.org/mod-doc",
        title="Updated Battery Brief",
        domain="example.org",
        provider="duckduckgo",
        authority_tier=AuthorityTier.ESTABLISHED_MEDIA,
        published_date="2025-03-05",
        date_provenance="modified",
        full_text="In recent reviews, laboratory prototypes reached 400 Wh/kg under controlled testing.",
    )

    claims, _ = await extract_claims_for_source(router, "solid state batteries", source, ["Performance"])
    assert len(claims) == 1
    assert claims[0].date_provenance == "modified"
    assert "Last Modified Date (publication date unknown): 2025-03-05" in captured_prompts[0]
    assert "Published Date: 2025-03-05" not in captured_prompts[0]

    # Markdown export distinguishes modified/published/created/unknown and drops invalid legacy dates
    report = ResearchReport(
        run_id="run_dates",
        topic="Date Provenance Check",
        depth="quick",
        executive_summary="Summary [S1].",
        sections=[
            ReportSection(
                section_id="SEC1",
                heading="Findings",
                content_markdown="Finding [S1][S2][S3].",
                source_ids=["S1", "S2", "S3"],
                claim_ids=[],
                consensus_score=1.0,
            )
        ],
        sources=[
            source,
            SourceDocument(
                source_id="S2",
                url="https://example.org/pub-doc",
                title="Published Paper",
                domain="example.org",
                provider="arxiv",
                authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
                published_date="1950-06-15",
                date_provenance="published",
                full_text="Archival text.",
            ),
            SourceDocument(
                source_id="S3",
                url="https://example.org/legacy-bad",
                title="Legacy Bad Date",
                domain="example.org",
                provider="tavily",
                authority_tier=AuthorityTier.GENERAL_WEB,
                published_date="2025-02-31",
                date_provenance=None,
                full_text="Legacy text.",
            ),
        ],
        evidence_graph=EvidenceGraph(),
        overall_consensus=1.0,
        metrics=RunMetrics(),
    )
    md = render_report_markdown(report)
    assert "· modified 2025-03-05" in md
    assert "· published 1950-06-15" in md
    assert "2025-02-31" not in md


@pytest.mark.parametrize(
    ("raw_date", "raw_prov", "expected_prompt_line", "expected_date", "expected_prov"),
    [
        (
            "2025-03-05",
            "modified",
            "Last Modified Date (publication date unknown): 2025-03-05",
            "2025-03-05",
            "modified",
        ),
        (
            "2025-04-01",
            "created",
            "Created Date (publication date unknown): 2025-04-01",
            "2025-04-01",
            "created",
        ),
        (
            "2025-07-01",
            "unknown",
            "Unclassified Source Date (publication date unknown): 2025-07-01",
            "2025-07-01",
            "unknown",
        ),
        (
            "2025-07-01",
            None,
            "Unclassified Source Date (publication date unknown): 2025-07-01",
            "2025-07-01",
            "unknown",
        ),
        (
            "2025-02-31",
            "published",
            "Publication Date: unknown",
            None,
            "unknown",
        ),
    ],
)
async def test_claim_verification_rejects_publication_year_from_non_published_or_invalid_metadata(
    raw_date: str,
    raw_prov: str | None,
    expected_prompt_line: str,
    expected_date: str | None,
    expected_prov: str,
) -> None:
    captured_prompts: list[str] = []

    class _YearClaimProvider(BaseLLMProvider):
        name = "fake-year-check"
        model = "fake-model"

        async def generate(self, system_prompt, user_prompt, *, temperature=0.2, json_mode=False, max_tokens=2048):
            captured_prompts.append(user_prompt)
            return LLMResponse(
                text=(
                    '{"claims": [{"statement": "This research was published in 2025 and reached 400 Wh/kg.", '
                    '"verbatim_quote": "laboratory prototypes reached 400 Wh/kg under controlled testing", '
                    '"topic_cluster": "Performance", "confidence": 0.9}]}'
                ),
                provider=self.name,
                model=self.model,
            )

    router = LLMRouter(fast_providers=[_YearClaimProvider()], min_interval_seconds=0.0)
    source = SourceDocument(
        source_id="S1",
        url="https://example.org/non-published",
        title="Battery Prototype Study",
        domain="example.org",
        provider="duckduckgo",
        authority_tier=AuthorityTier.ESTABLISHED_MEDIA,
        published_date=raw_date,
        date_provenance=raw_prov,  # type: ignore[arg-type]
        full_text="In recent reviews, laboratory prototypes reached 400 Wh/kg under controlled testing.",
    )

    claims, _ = await extract_claims_for_source(router, "solid state batteries", source, ["Performance"])
    assert len(claims) == 1
    claim = claims[0]
    assert expected_prompt_line in captured_prompts[0]
    assert "Published Date:" not in captured_prompts[0]
    assert claim.quote_verified is False
    assert claim.receipt_source == "none"
    assert "2025" in claim.verification_note
    assert claim.published_date == expected_date
    assert claim.date_provenance == expected_prov


async def test_claim_verification_grounds_publication_year_only_for_valid_published_metadata() -> None:
    captured_prompts: list[str] = []

    class _YearClaimProvider(BaseLLMProvider):
        name = "fake-year-check"
        model = "fake-model"

        async def generate(self, system_prompt, user_prompt, *, temperature=0.2, json_mode=False, max_tokens=2048):
            captured_prompts.append(user_prompt)
            return LLMResponse(
                text=(
                    '{"claims": [{"statement": "This research was published in 2025 and reached 400 Wh/kg.", '
                    '"verbatim_quote": "laboratory prototypes reached 400 Wh/kg under controlled testing", '
                    '"topic_cluster": "Performance", "confidence": 0.9}]}'
                ),
                provider=self.name,
                model=self.model,
            )

    router = LLMRouter(fast_providers=[_YearClaimProvider()], min_interval_seconds=0.0)
    source = SourceDocument(
        source_id="S1",
        url="https://example.org/published-study",
        title="Battery Prototype Study",
        domain="example.org",
        provider="arxiv",
        authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
        published_date="2025-03-04",
        date_provenance="published",
        full_text="In recent reviews, laboratory prototypes reached 400 Wh/kg under controlled testing.",
    )

    claims, _ = await extract_claims_for_source(router, "solid state batteries", source, ["Performance"])
    assert len(claims) == 1
    claim = claims[0]
    assert "Published Date: 2025-03-04" in captured_prompts[0]
    assert claim.quote_verified is True
    assert claim.receipt_source == "full_text"
    assert claim.published_date == "2025-03-04"
    assert claim.date_provenance == "published"
