"""Offline regression tests for safe Markdown metadata escaping in report export (M3-09)."""

from __future__ import annotations

import markdown_it
import pytest

from evidentia.api.demo_data import build_demo_report
from evidentia.engine.synthesizer import (
    escape_markdown_label,
    format_markdown_code_span,
    format_markdown_source_link,
    render_report_markdown,
    sanitize_markdown_url,
)
from evidentia.models.schemas import (
    AuthorityTier,
    EvidenceGraph,
    ReportSection,
    ResearchReport,
    RunMetrics,
    SourceDocument,
)

_COMMONMARK = markdown_it.MarkdownIt("commonmark")


def _extract_commonmark_links(md_text: str) -> list[tuple[str, str]]:
    """Parse Markdown with CommonMark and return every emitted (href, text) link tuple."""
    links: list[tuple[str, str]] = []
    tokens = _COMMONMARK.parse(md_text)
    for token in tokens:
        if token.type != "inline" or not token.children:
            continue
        in_link = False
        href = ""
        text_parts: list[str] = []
        for child in token.children:
            if child.type == "link_open":
                in_link = True
                href = str(child.attrGet("href") or "")
                text_parts = []
            elif child.type == "link_close" and in_link:
                links.append((href, "".join(text_parts)))
                in_link = False
            elif in_link and child.type in {"text", "code_inline"}:
                text_parts.append(child.content)
    return links


def _extract_commonmark_text(md_text: str) -> str:
    """Parse Markdown with CommonMark and return the rendered inline plain text."""
    parts: list[str] = []
    for token in _COMMONMARK.parse(md_text):
        if token.type != "inline" or not token.children:
            continue
        for child in token.children:
            if child.type in {"text", "code_inline"}:
                parts.append(child.content)
            elif child.type == "softbreak":
                parts.append("\n")
    return "".join(parts)


def test_sanitize_markdown_url_encodes_spaces_and_parentheses_and_preserves_clean_urls() -> None:
    # Clean URLs stay byte-for-byte unchanged
    assert (
        sanitize_markdown_url("https://arxiv.org/abs/2501.00001?v=2#abstract")
        == "https://arxiv.org/abs/2501.00001?v=2#abstract"
    )
    # Existing percent-encoding is never double-encoded
    assert (
        sanitize_markdown_url("https://example.org/already%20encoded?q=a%26b")
        == "https://example.org/already%20encoded?q=a%26b"
    )
    # Parentheses, spaces, brackets, angle brackets, quotes, and backslashes in path/query/fragment are encoded
    assert (
        sanitize_markdown_url("https://en.wikipedia.org/wiki/Python_(programming_language)")
        == "https://en.wikipedia.org/wiki/Python_%28programming_language%29"
    )
    assert (
        sanitize_markdown_url("https://example.org/files/Annual Report (2025).pdf")
        == "https://example.org/files/Annual%20Report%20%282025%29.pdf"
    )
    assert (
        sanitize_markdown_url("https://example.org/unbalanced)paren(test?q=a<b&r=c\\d#[1]")
        == "https://example.org/unbalanced%29paren%28test?q=a%3Cb&r=c%5Cd#%5B1%5D"
    )
    # IPv6 literal hosts stay valid while path is safely encoded
    assert (
        sanitize_markdown_url("https://[2001:db8::1]:8443/report (v1)")
        == "https://[2001:db8::1]:8443/report%20%28v1%29"
    )
    # Scheme is normalized to lowercase
    assert sanitize_markdown_url("  HTTPS://example.org/doc  ") == "https://example.org/doc"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "javascript:alert(1)",
        "JAVASCRIPT:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "vbscript:msgbox(1)",
        "file:///etc/passwd",
        "blob:https://example.org/123",
        "ftp://example.org/archive.zip",
        "mailto:user@example.org",
        "https://user:pass@example.org/secret",
        "https://user@example.org/secret",
        "https://@example.org/secret",
        "https://example.org/a\nb",
        "https://example.org/a\rb",
        "https://example.org/a\tb",
        "https://example.org/a\x00b",
        "https://example.org/a\u202eb",
        "https://example.org/a\u200bb",
        "/relative/path",
        "//example.org/protocol-relative",
        "not a url",
        "https://",
        "https://exa mple.org/path",
        "https://example.org:99999/path",
        "https://example.org:0/path",
        "https://example.org:abc/path",
        f"https://example.org:{'9' * 5000}/path",
        "https://exam<ple>.org/path",
        "https://example.org)evil/path",
        "https://foo[bar]/path",
    ],
)
def test_sanitize_markdown_url_rejects_unsafe_or_malformed_destinations(bad_url: str) -> None:
    assert sanitize_markdown_url(bad_url) is None


def test_escape_markdown_label_and_code_span_handle_special_characters() -> None:
    assert escape_markdown_label("[arXiv] Paper (2025)") == r"\[arXiv\] Paper (2025)"
    assert escape_markdown_label("R&D &alpha; &#65; &copy;") == r"R\&D \&alpha; \&#65; \&copy;"
    assert escape_markdown_label(r"Trail\]") == r"Trail\\\]"
    assert escape_markdown_label("Line1\n- Fake bullet\r\n\tLine2") == "Line1 - Fake bullet Line2"
    assert escape_markdown_label("   ") == "Untitled source"

    assert format_markdown_code_span("arxiv.org") == "`arxiv.org`"
    assert format_markdown_code_span("weird`host") == "``weird`host``"
    assert format_markdown_code_span("`edge`") == "`` `edge` ``"
    assert format_markdown_code_span("line1\nline2") == "`line1 line2`"
    assert format_markdown_code_span("") == "`unknown`"


def test_format_markdown_source_link_parses_cleanly_under_commonmark() -> None:
    # 1. Bracketed title + URL with spaces and unbalanced parentheses produces one exact link
    md_valid = format_markdown_source_link(
        "Evil](javascript:alert(1))[Fake & [arXiv] Study",
        "https://example.org/Annual Report (2025)/item)1",
    )
    links = _extract_commonmark_links(md_valid)
    assert links == [
        (
            "https://example.org/Annual%20Report%20%282025%29/item%291",
            "Evil](javascript:alert(1))[Fake & [arXiv] Study",
        )
    ]

    # 2. Title with backticks, angle brackets, and trailing backslash parses cleanly alongside trailing code span
    md_tricky = (
        format_markdown_source_link(
            r"Broken `tick <script>x</script> and Trail\]",
            "https://en.wikipedia.org/wiki/Python_(programming_language)",
        )
        + " — `example.org`"
    )
    links = _extract_commonmark_links(md_tricky)
    assert links == [
        (
            "https://en.wikipedia.org/wiki/Python_%28programming_language%29",
            r"Broken `tick <script>x</script> and Trail\]",
        )
    ]
    rendered_html = _COMMONMARK.render(md_tricky)
    assert "<script>" not in rendered_html
    assert "<code>example.org</code>" in rendered_html

    # 3. Unsafe URL renders strictly inert text with zero links and never leaks credentials or javascript:
    for unsafe_url in (
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "https://alice:s3cr3t@example.org/private",
        "/relative/only",
    ):
        md_inert = format_markdown_source_link("Untrusted [Draft] https://spoof.example", unsafe_url)
        assert _extract_commonmark_links(md_inert) == []
        assert "javascript:" not in md_inert
        assert "s3cr3t" not in md_inert
        assert "`https://spoof.example`" in md_inert


def test_format_markdown_source_link_preserves_literal_entities_in_label_destination_and_inert() -> None:
    # Benign title and query URL containing HTML-entity-like sequences must parse back literally
    # without decoding `&alpha;` -> `α`, `&copy;` -> `©`, or `&#65;` -> `A`, and without percent-encoding `&`.
    title = "Notes on &alpha;, &copy;, &#65;, &#x41;, and R&D"
    url = "https://example.org/search?a=1&alpha;=2&copy;=3&#65;=4&#x41;=5&b=6"

    md_link = format_markdown_source_link(title, url)
    assert "%26" not in md_link
    links = _extract_commonmark_links(md_link)
    assert links == [(url, title)]

    # Inert fallback for unsafe URLs also preserves literal entity text and emits zero links
    inert_title = "Untrusted &alpha; &copy; &#65; note with https://spoof.example?x=1&alpha;=2"
    md_inert = format_markdown_source_link(inert_title, "javascript:alert(1)")
    assert _extract_commonmark_links(md_inert) == []
    assert _extract_commonmark_text(md_inert) == inert_title


def test_render_report_markdown_safely_escapes_sources_while_preserving_prose_and_code() -> None:
    prose_paragraph = (
        "First paragraph cites [S1] and [S2] with inline `values = [S1, C2]`.\n\n"
        "Second paragraph preserves *emphasis* and a fenced block:\n\n"
        "```python\n"
        "def score(items):\n"
        "    return [items[0], '[S1](https://example.org)']\n"
        "```"
    )
    report = ResearchReport(
        run_id="run_md_export",
        topic="Markdown Export Safety",
        depth="standard",
        executive_summary="Executive summary paragraph one [S1].\n\nParagraph two with `inline_code`.",
        sections=[
            ReportSection(
                section_id="SEC1",
                heading="Findings",
                content_markdown=prose_paragraph,
                source_ids=["S1", "S2", "S3"],
                claim_ids=[],
                consensus_score=0.9,
                contested=False,
            )
        ],
        sources=[
            SourceDocument(
                source_id="S1",
                url="https://en.wikipedia.org/wiki/Python_(programming_language)?ref=1&alpha;=2&copy;=3",
                title="[arXiv] Python [3.13] *Free-Threaded* &alpha; Spec",
                domain="en.wikipedia.org",
                provider="wikipedia",
                authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
                published_date="2025-05-01",
                date_provenance="published",
                word_count=420,
            ),
            SourceDocument(
                source_id="S2",
                url="https://example.org/files/Q4 Report (Final) v2.pdf",
                title="Evil](javascript:alert(1))[Injected `tick\n- injected bullet",
                domain="example.org`bad\nline",
                provider="tavily`bad",
                authority_tier=AuthorityTier.GENERAL_WEB,
                word_count=310,
            ),
            SourceDocument(
                source_id="S3",
                url="javascript:alert(1)",
                title="Unsafe [Script] Source",
                domain="bad.example",
                provider="duckduckgo",
                authority_tier=AuthorityTier.GENERAL_WEB,
                word_count=50,
            ),
        ],
        evidence_graph=EvidenceGraph(),
        overall_consensus=0.9,
        metrics=RunMetrics(),
    )

    md = render_report_markdown(report)

    # Paragraphs, citations, and fenced code blocks in summary & sections remain verbatim unchanged
    assert report.executive_summary in md
    assert prose_paragraph in md

    # Section ledger and Full Source Registry both emit valid links for S1/S2 and zero links for S3
    section_ledger = md.split("### Sources Used in This Section", 1)[1].split("## Full Source Registry", 1)[0]
    full_registry = md.split("## Full Source Registry", 1)[1]

    for block in (section_ledger, full_registry):
        parsed_links = _extract_commonmark_links(block)
        assert parsed_links == [
            (
                "https://en.wikipedia.org/wiki/Python_%28programming_language%29?ref=1&alpha;=2&copy;=3",
                "[arXiv] Python [3.13] *Free-Threaded* &alpha; Spec",
            ),
            (
                "https://example.org/files/Q4%20Report%20%28Final%29%20v2.pdf",
                "Evil](javascript:alert(1))[Injected `tick - injected bullet",
            ),
        ]
        # No parsed link ever uses a javascript: href and no raw injected list item appears
        assert all(href.startswith(("http://", "https://")) for href, _ in parsed_links)
        assert r"Evil\](javascript:alert(1))\[Injected \`tick - injected bullet" in block
        assert "\n- injected bullet" not in block
        # S3 appears as inert text without leaking its javascript: URL
        s3_lines = [line for line in block.splitlines() if line.startswith("- **[S3]**")]
        assert len(s3_lines) == 1
        assert s3_lines[0].startswith(r"- **[S3]** Unsafe \[Script\] Source —")
        assert "javascript:" not in s3_lines[0]

    # Malicious backticks/newlines in domain & provider are safely fenced in inline code spans
    assert "``example.org`bad line``" in section_ledger
    assert "``tavily`bad``" in full_registry


def test_demo_report_markdown_exports_valid_bracketed_arxiv_link() -> None:
    demo = build_demo_report()
    registry = demo.markdown.split("## Full Source Registry", 1)[1]
    links = _extract_commonmark_links(registry)
    assert len(links) == len(demo.sources)
    assert links[0][1].startswith("[arXiv] Interfacial Stability")
    assert links[0][0].startswith("https://")
