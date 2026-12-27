"""Clean HTML/PDF content extraction, publication-date detection, and the verbatim quote verifier."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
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
    resolve_public_url,
    validate_public_url_syntax,
)

# Cleaned page text kept per source. Passage selection later decides what the LLM actually reads.
MAX_PAGE_CHARS = 20000


@dataclass
class FetchedPage:
    """Result of fetching and cleaning one URL."""

    text: str = ""
    published_date: str | None = None
    content_kind: str = "html"  # html | text | pdf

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


@asynccontextmanager
async def _pinned_get(
    logical_url: httpx.URL,
    addresses: tuple[str, ...],
    timeout: float,
    headers: dict[str, str],
) -> AsyncIterator[httpx.Response]:
    """Connect only to validated IPs, preserving the original HTTP Host and TLS name."""
    # Never reuse an IP's connection for another hostname or inherit an environment proxy.
    async with httpx.AsyncClient(
        timeout=timeout, follow_redirects=False, trust_env=False, headers=headers
    ) as client:
        async with AsyncExitStack() as stack:
            last_error: Exception | None = None
            for address in addresses[:4]:
                pinned_url = logical_url.copy_with(host=address)
                try:
                    response = await stack.enter_async_context(client.stream(
                        "GET", pinned_url,
                        headers={"Host": logical_url.netloc.decode("ascii")},
                        extensions={"sni_hostname": logical_url.raw_host.decode("ascii")},
                    ))
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    last_error = exc
                    continue
                yield response
                return
            if last_error is not None:
                raise last_error
            raise httpx.ConnectError("No validated public address")


async def fetch_and_extract_page(url: str, timeout: float = 12.0) -> FetchedPage:
    """Fetch public HTML, plain text or PDF with pinned DNS, bounded redirects and body size."""
    current_url = url
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,text/plain,application/pdf;q=0.9",
        "Accept-Encoding": "identity",
    }
    try:
        for _ in range(MAX_REDIRECT_HOPS + 1):
            # Canonicalize using the same HTTP parser used for the eventual request.
            checked = validate_public_url_syntax(current_url)
            if checked is None:
                return FetchedPage()
            logical_url = httpx.URL(checked)
            resolved = await asyncio.wait_for(resolve_public_url(str(logical_url)), timeout)
            if resolved is None:
                return FetchedPage()
            async with _pinned_get(logical_url, resolved[1], timeout, headers) as resp:
                if resp.status_code in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location")
                    if not location:
                        return FetchedPage()
                    current_url = urljoin(str(logical_url), location)
                    continue

                if resp.status_code >= 400:
                    return FetchedPage()

                # Do not decompress an untrusted body before the byte cap.
                if (resp.headers.get("content-encoding") or "identity").lower().strip() != "identity":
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


# Match numeric spans before normalizing surrounding punctuation. Signs, decimals,
# grouping separators, percent/permille markers, currency symbols, ranges, and
# ratios/fractions are retained as part of the atomic receipt token without
# inferring equivalence across formats or units.
_RECEIPT_HS = r"[ \t\u00a0\u202f]"
_RECEIPT_SIGN = r"[+\-\u2212\u00b1]"
_RECEIPT_CURR_SYM = r"[$€£¥₹₩¢₽₺₴₦₱₫฿₪₡₲₵₸\uff04\uffe0\uffe1\uffe5\uffe6]"
_RECEIPT_CURR_PREFIX = rf"(?:(?<!\w)[a-z]{{1,3}}\$|{_RECEIPT_CURR_SYM})"
_RECEIPT_COMPOUND_CURR = rf"(?:[a-z]{{1,3}}\$|{_RECEIPT_CURR_SYM})"
_RECEIPT_CORE_NUM = (
    rf"(?:\d+(?:[.,'\u2019]\d+|{_RECEIPT_HS}\d{{3}}(?!\d))*|[.,]\d+)"
    rf"(?:[eE][+\-\u2212]?\d+)?"
)
_RECEIPT_NUM_SUFFIX = (
    rf"(?:{_RECEIPT_HS}*[%\u2030\u2031\uff05\ufe6a\u066a]\+?"
    rf"|\+(?!{_RECEIPT_HS}*(?:{_RECEIPT_COMPOUND_CURR}|\d|[.,]\d))"
    rf"|{_RECEIPT_HS}*{_RECEIPT_CURR_SYM}(?!{_RECEIPT_HS}*{_RECEIPT_SIGN}?{_RECEIPT_HS}*(?:\d|[.,]\d))"
    rf"|\w*)"
)
_RECEIPT_ATOM_PREFIX = (
    rf"(?:(?<!\w){_RECEIPT_SIGN}{_RECEIPT_HS}*(?:{_RECEIPT_CURR_PREFIX}{_RECEIPT_HS}*)?"
    rf"|{_RECEIPT_CURR_PREFIX}{_RECEIPT_HS}*(?:{_RECEIPT_SIGN}{_RECEIPT_HS}*)?"
    rf"|(?<!\w))"
)
_RECEIPT_COMPOUND_ATOM = (
    rf"(?:{_RECEIPT_SIGN}{_RECEIPT_HS}*(?:{_RECEIPT_COMPOUND_CURR}{_RECEIPT_HS}*)?"
    rf"|{_RECEIPT_COMPOUND_CURR}{_RECEIPT_HS}*(?:{_RECEIPT_SIGN}{_RECEIPT_HS}*)?)?"
    rf"{_RECEIPT_CORE_NUM}{_RECEIPT_NUM_SUFFIX}"
)
# Range dashes / tilde / plus-minus and slash/fraction/ratio marks accept optional
# horizontal spaces on either side (including asymmetric 50 /100 and 50/ 100);
# ASCII ':' requires either no spaces (50:100) or symmetric spaces (50 : 100)
# so prose colons ("In 2025: 500") are not fused.
_RECEIPT_COMPOUND_SEP = (
    rf"(?:{_RECEIPT_HS}*[-\u2010\u2011\u2012\u2013\u2014\u2212~\u00b1/\u2044\u2215\uff0f\u2236]{_RECEIPT_HS}*"
    rf"|{_RECEIPT_HS}+:{_RECEIPT_HS}+"
    rf"|:)"
)
_RECEIPT_NUMBER_RE = re.compile(
    rf"{_RECEIPT_ATOM_PREFIX}{_RECEIPT_CORE_NUM}{_RECEIPT_NUM_SUFFIX}"
    rf"(?:{_RECEIPT_COMPOUND_SEP}{_RECEIPT_COMPOUND_ATOM})*"
)


def _receipt_tokens(text: str) -> list[str]:
    """Normalize prose while keeping each explicit numeric token intact."""
    tokens: list[str] = []
    lowered = text.lower()
    end = 0
    for match in _RECEIPT_NUMBER_RE.finditer(lowered):
        tokens.extend(_normalize_for_quote_match(lowered[end:match.start()]).split())
        tokens.append(re.sub(r"\s+", " ", match.group()))
        end = match.end()
    tokens.extend(_normalize_for_quote_match(lowered[end:]).split())
    return tokens


def verify_quote_in_text(quote: str, source_text: str) -> bool:
    """Verify a contiguous whole-token quote after prose punctuation normalization.

    Approximate or paraphrased matches are not verified verbatim receipts.
    Meaningful punctuation in numbers is retained, without inferring equivalence.
    """
    quote_tokens = _receipt_tokens(quote)
    source_tokens = _receipt_tokens(source_text)
    if len(" ".join(quote_tokens)) < 12 or not source_tokens:
        return False

    size = len(quote_tokens)
    return any(
        source_tokens[i:i + size] == quote_tokens
        for i in range(len(source_tokens) - size + 1)
    )


def find_ungrounded_numbers(statement: str, *evidence_texts: str) -> list[str]:
    """Return numeric tokens in a claim statement that appear in none of the evidence texts.

    Quote verification proves the quote exists; this second check catches the common failure
    where the paraphrased *statement* changes a figure, year, or percentage that the quote and
    source never mention (e.g. quote says "400 Wh/kg", statement says "500 Wh/kg").
    """
    stmt_nums = _extract_numeric_tokens(_receipt_tokens(statement))
    if not stmt_nums:
        return []
    evidence_tokens: set[str] = set()
    for text in evidence_texts:
        if text:
            evidence_tokens.update(_receipt_tokens(text))
    return sorted(n for n in stmt_nums if n not in evidence_tokens)
