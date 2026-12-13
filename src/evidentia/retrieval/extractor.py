"""Clean HTML/PDF content extraction, publication-date detection, and the verbatim quote verifier."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
import io
import json
import re
from urllib.parse import urljoin
from bs4 import BeautifulSoup
import httpx

from evidentia.security import (
    MAX_FETCH_BYTES,
    MAX_PDF_FETCH_BYTES,
    MAX_PDF_PAGES,
    MAX_REDIRECT_HOPS,
    sanitize_untrusted_text,
    validate_public_url_for_fetch,
)

# Cleaned page text kept per source. Passage selection later decides what the LLM actually reads.
MAX_PAGE_CHARS = 20000


@dataclass
class FetchedPage:
    """Result of fetching and cleaning one URL."""

    text: str = ""
    published_date: str | None = None
    content_kind: str = "html"  # html | text | pdf

NEGATION_TOKENS = frozenset({
    "not", "no", "never", "neither", "nor", "cannot", "cant", "dont", "doesnt",
    "didnt", "isnt", "arent", "wasnt", "werent", "wont", "wouldnt", "shouldnt",
    "couldnt", "unlikely", "without", "none", "false",
})

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 EvidentiaResearch/0.1"
)


def extract_clean_text_from_html(html: str, max_chars: int = MAX_PAGE_CHARS) -> str:
    """Extract readable article text from HTML.

    Uses `trafilatura` if optionally installed, otherwise falls back cleanly to a
    pure-Python BeautifulSoup readability extractor (guaranteed compatible with Python 3.15!).
    """
    try:
        import trafilatura  # type: ignore

        extracted = trafilatura.extract(html, include_comments=False, include_tables=True)
        if extracted and len(extracted.strip()) > 150:
            return extracted.strip()[:max_chars]
    except Exception:
        pass

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"]):
        tag.decompose()

    main = soup.find("article") or soup.find("main") or soup.body or soup
    chunks: list[str] = []
    for elem in main.find_all(["h1", "h2", "h3", "p", "li"]):
        text = " ".join(elem.get_text(" ", strip=True).split())
        if len(text) >= 25:
            chunks.append(text)

    if not chunks:
        fallback = " ".join(main.get_text(" ", strip=True).split())
        return fallback[:max_chars]

    return "\n\n".join(chunks)[:max_chars]


_DATE_META_KEYS = (
    ("property", "article:published_time"),
    ("name", "article:published_time"),
    ("property", "og:published_time"),
    ("name", "citation_publication_date"),
    ("name", "citation_date"),
    ("name", "dc.date"),
    ("name", "dc.date.issued"),
    ("name", "dcterms.date"),
    ("name", "date"),
    ("name", "pubdate"),
    ("name", "publish-date"),
    ("name", "publication_date"),
    ("itemprop", "datePublished"),
    ("property", "article:modified_time"),
)

_ISO_DATE_RE = re.compile(r"((?:19|20)\d{2})[-/.](\d{1,2})[-/.](\d{1,2})")
_YEAR_MONTH_RE = re.compile(r"((?:19|20)\d{2})[-/.](\d{1,2})(?![-/.\d])")


def normalize_date(raw: str | None) -> str | None:
    """Normalize assorted date strings to YYYY-MM-DD (or YYYY-MM), rejecting implausible values."""
    if not raw:
        return None
    text = str(raw).strip()
    max_year = datetime.now(timezone.utc).year + 1
    m = _ISO_DATE_RE.search(text)
    if m:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1990 <= year <= max_year and 1 <= month <= 12 and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"
    m = _YEAR_MONTH_RE.search(text)
    if m:
        year, month = int(m.group(1)), int(m.group(2))
        if 1990 <= year <= max_year and 1 <= month <= 12:
            return f"{year:04d}-{month:02d}"
    # PDF metadata style: D:20240115...
    m = re.search(r"D:((?:19|20)\d{2})(\d{2})(\d{2})", text)
    if m:
        return normalize_date(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
    return None


def _json_ld_dates(node: object) -> list[str]:
    found: list[str] = []
    if isinstance(node, dict):
        for key in ("datePublished", "dateCreated", "uploadDate"):
            val = node.get(key)
            if isinstance(val, str):
                found.append(val)
        for val in node.values():
            if isinstance(val, (dict, list)):
                found.extend(_json_ld_dates(val))
    elif isinstance(node, list):
        for item in node:
            found.extend(_json_ld_dates(item))
    return found


def extract_published_date(html: str) -> str | None:
    """Detect a page's publication date from meta tags, JSON-LD, or <time> elements."""
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return None

    for attr, key in _DATE_META_KEYS:
        tag = soup.find("meta", attrs={attr: re.compile(f"^{re.escape(key)}$", re.IGNORECASE)})
        if tag and tag.get("content"):
            date = normalize_date(tag.get("content"))
            if date:
                return date

    for script in soup.find_all("script", attrs={"type": "application/ld+json"})[:6]:
        raw = script.string or script.get_text() or ""
        if not raw.strip() or len(raw) > 200_000:
            continue
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            continue
        for candidate in _json_ld_dates(data):
            date = normalize_date(candidate)
            if date:
                return date

    time_tag = soup.find("time", attrs={"datetime": True})
    if time_tag:
        return normalize_date(time_tag.get("datetime"))
    return None


def extract_text_from_pdf(data: bytes, *, max_pages: int = MAX_PDF_PAGES) -> tuple[str, str | None]:
    """Extract plain text (and creation date) from a PDF using the optional `pypdf` package."""
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        return "", None

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            return "", None
        pages: list[str] = []
        for page in reader.pages[:max_pages]:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                continue
        date = None
        try:
            meta = reader.metadata
            if meta is not None:
                date = normalize_date(str(meta.get("/CreationDate") or ""))
        except Exception:
            date = None
    except Exception:
        return "", None

    # Re-flow hard-wrapped PDF lines into paragraphs and repair hyphenated line breaks
    text = "\n".join(pages)
    text = re.sub(r"-\n(?=[a-z])", "", text)
    text = re.sub(r"(?<![.!?:])\n(?=[a-z0-9(])", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), date


def _looks_like_pdf(url: str, content_type: str) -> bool:
    if "application/pdf" in content_type:
        return True
    return "octet-stream" in content_type and url.lower().split("?", 1)[0].endswith(".pdf")


async def _read_capped(resp: httpx.Response, limit: int) -> bytes:
    """Stream a response body with a strict byte cap to prevent memory exhaustion."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.aiter_bytes():
        total += len(chunk)
        if total > limit:
            chunks.append(chunk[: max(0, limit - (total - len(chunk)))])
            break
        chunks.append(chunk)
    return b"".join(chunks)


async def fetch_and_extract_page(url: str, timeout: float = 12.0) -> FetchedPage:
    """Fetch a public URL safely (per-hop SSRF validation, byte caps) and return cleaned text + date.

    Supports HTML, plain text, and PDF documents. Any failure returns an empty FetchedPage.
    """
    current_url = await validate_public_url_for_fetch(url)
    if current_url is None:
        return FetchedPage()

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,text/plain,application/pdf;q=0.9",
    }
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, headers=headers) as client:
            for _ in range(MAX_REDIRECT_HOPS + 1):
                async with client.stream("GET", current_url) as resp:
                    if resp.status_code in {301, 302, 303, 307, 308}:
                        location = resp.headers.get("location")
                        if not location:
                            return FetchedPage()
                        next_candidate = urljoin(current_url, location)
                        validated_next = await validate_public_url_for_fetch(next_candidate)
                        if validated_next is None:
                            return FetchedPage()
                        current_url = validated_next
                        continue

                    if resp.status_code >= 400:
                        return FetchedPage()

                    content_type = (resp.headers.get("content-type") or "").lower()
                    if _looks_like_pdf(current_url, content_type):
                        data = await _read_capped(resp, MAX_PDF_FETCH_BYTES)
                        text, date = await asyncio.wait_for(
                            asyncio.to_thread(extract_text_from_pdf, data), timeout=max(10.0, timeout * 2)
                        )
                        return FetchedPage(
                            text=sanitize_untrusted_text(text, max_chars=MAX_PAGE_CHARS),
                            published_date=date,
                            content_kind="pdf",
                        )

                    if (
                        "text/plain" not in content_type
                        and "html" not in content_type
                        and "xml" not in content_type
                    ):
                        return FetchedPage()

                    raw = await _read_capped(resp, MAX_FETCH_BYTES)
                    raw_text = raw.decode(resp.encoding or "utf-8", errors="replace")
                    if "text/plain" in content_type:
                        return FetchedPage(
                            text=sanitize_untrusted_text(raw_text.strip(), max_chars=MAX_PAGE_CHARS),
                            content_kind="text",
                        )
                    return FetchedPage(
                        text=sanitize_untrusted_text(
                            extract_clean_text_from_html(raw_text, max_chars=MAX_PAGE_CHARS),
                            max_chars=MAX_PAGE_CHARS,
                        ),
                        published_date=extract_published_date(raw_text),
                        content_kind="html",
                    )
            return FetchedPage()
    except Exception:
        return FetchedPage()


async def fetch_and_extract_url(url: str, timeout: float = 12.0) -> str:
    """Backward-compatible helper returning only the cleaned text of a URL."""
    return (await fetch_and_extract_page(url, timeout=timeout)).text


def _normalize_for_quote_match(text: str) -> str:
    lowered = text.lower()
    lowered = re.sub(r"[\u2018\u2019\u201c\u201d\"'`]", "", lowered)
    lowered = re.sub(r"[^\w\s]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def _extract_numeric_tokens(tokens: list[str]) -> set[str]:
    return {t for t in tokens if any(ch.isdigit() for ch in t)}


def verify_quote_in_text(quote: str, source_text: str) -> bool:
    """Deterministic 'Receipt Verification': checks if an LLM-extracted quote exists in the source.

    1. Normalized exact substring match (handles minor punctuation/smart-quote variations).
    2. Ordered sliding-window sequence alignment (>= 85% ordered token match for quotes >= 6 words)
       that strictly preserves negation polarity and numeric tokens so altered or inverted quotes
       cannot falsely verify.
    """
    norm_quote = _normalize_for_quote_match(quote)
    norm_source = _normalize_for_quote_match(source_text)

    if not norm_quote or len(norm_quote) < 12 or not norm_source:
        return False

    if norm_quote in norm_source:
        return True

    q_tokens = norm_quote.split()
    s_tokens = norm_source.split()
    if len(q_tokens) < 6 or len(s_tokens) < len(q_tokens):
        return False

    q_nums = _extract_numeric_tokens(q_tokens)
    q_negs = {t for t in q_tokens if t in NEGATION_TOKENS}
    win = len(q_tokens)
    step_win = min(len(s_tokens), win + 4)

    for i in range(0, len(s_tokens) - win + 1):
        window_tokens = s_tokens[i : i + step_win]
        matcher = SequenceMatcher(None, q_tokens, window_tokens, autojunk=False)
        blocks = [b for b in matcher.get_matching_blocks() if b.size > 0]
        if not blocks:
            continue
        matched_count = sum(b.size for b in blocks)
        if matched_count / len(q_tokens) < 0.85:
            continue

        # Inspect the aligned source span (including slots for any dropped leading/trailing tokens)
        # so dropping a negation word like "not" can never slip past fuzzy matching.
        span_start = blocks[0].b
        span_end = blocks[-1].b + blocks[-1].size
        leading_skipped = blocks[0].a
        trailing_skipped = len(q_tokens) - (blocks[-1].a + blocks[-1].size)
        abs_start = max(0, i + span_start - leading_skipped - (1 if leading_skipped > 0 else 0))
        abs_end = min(len(s_tokens), i + span_end + trailing_skipped)
        aligned_span = s_tokens[abs_start:abs_end]

        span_nums = _extract_numeric_tokens(aligned_span)
        if not q_nums.issubset(span_nums):
            continue

        span_negs = {t for t in aligned_span if t in NEGATION_TOKENS}
        if q_negs != span_negs:
            continue

        return True
    return False


def find_ungrounded_numbers(statement: str, *evidence_texts: str) -> list[str]:
    """Return numeric tokens in a claim statement that appear in none of the evidence texts.

    Quote verification proves the quote exists; this second check catches the common failure
    where the paraphrased *statement* changes a figure, year, or percentage that the quote and
    source never mention (e.g. quote says "400 Wh/kg", statement says "500 Wh/kg").
    """
    stmt_nums = _extract_numeric_tokens(_normalize_for_quote_match(statement).split())
    if not stmt_nums:
        return []
    evidence_tokens: set[str] = set()
    for text in evidence_texts:
        if text:
            evidence_tokens.update(_normalize_for_quote_match(text).split())
    return sorted(n for n in stmt_nums if n not in evidence_tokens)
