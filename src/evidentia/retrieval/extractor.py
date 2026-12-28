"""Clean HTML/PDF content extraction, publication-date detection, and the verbatim quote verifier."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import date as calendar_date, datetime, timezone
from email.utils import parsedate_to_datetime
import io
import json
import re
import threading
import time
from urllib.parse import urljoin
from bs4 import BeautifulSoup
import httpx

from evidentia.cancellation import current_cancel_event, is_cancelled, raise_if_cancelled
from evidentia.models.schemas import DateProvenance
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
# Hard ceiling on concurrent CPU-heavy HTML/PDF extraction worker threads off the asyncio event loop.
# Using a dedicated bounded ThreadPoolExecutor ensures worker permits stay held until the thread
# genuinely finishes—even when an awaiting coroutine is cancelled or hits a PDF timeout—without
# delaying cancellation responsiveness on the event loop.
EXTRACT_MAX_CONCURRENCY = 4
_PDF_EXTRACT_MIN_TIMEOUT = 10.0
_EXTRACT_EXECUTOR_LOCK = threading.Lock()
_EXTRACT_EXECUTOR: ThreadPoolExecutor | None = None
_WORKER_STOP_STATE = threading.local()


def _worker_stopped() -> bool:
    stop_check = getattr(_WORKER_STOP_STATE, "stop_check", None)
    if stop_check is not None and stop_check():
        return True
    deadline = getattr(_WORKER_STOP_STATE, "deadline", None)
    if deadline is not None and time.monotonic() >= deadline:
        return True
    return False


def _get_extract_executor() -> ThreadPoolExecutor:
    global _EXTRACT_EXECUTOR
    with _EXTRACT_EXECUTOR_LOCK:
        if _EXTRACT_EXECUTOR is None:
            _EXTRACT_EXECUTOR = ThreadPoolExecutor(
                max_workers=EXTRACT_MAX_CONCURRENCY,
                thread_name_prefix="evidentia-extract",
            )
        return _EXTRACT_EXECUTOR


async def _run_in_extract_executor(
    func,
    *args,
    stop_check: Callable[[], bool] | None = None,
    deadline: float | None = None,
):
    loop = asyncio.get_running_loop()

    def _invoke():
        _WORKER_STOP_STATE.stop_check = stop_check
        _WORKER_STOP_STATE.deadline = deadline
        try:
            if _worker_stopped():
                return "", None, ExtractedDate(date=None, provenance="unknown")
            return func(*args)
        finally:
            _WORKER_STOP_STATE.stop_check = None
            _WORKER_STOP_STATE.deadline = None

    return await loop.run_in_executor(_get_extract_executor(), _invoke)


# Documented historical date acceptance range for source metadata normalization:
# Gregorian calendar dates from 1900-01-01 through (current UTC year + 1).
MIN_SUPPORTED_DATE_YEAR = 1900

VALID_DATE_PROVENANCES: frozenset[str] = frozenset({"published", "modified", "created", "unknown"})
_DATE_PROVENANCE_RANK: dict[DateProvenance, int] = {
    "published": 3,
    "created": 2,
    "modified": 1,
    "unknown": 0,
}


@dataclass(frozen=True)
class ExtractedDate:
    """Normalized calendar date paired with its metadata provenance."""

    date: str | None = None
    provenance: DateProvenance = "unknown"


@dataclass
class FetchedPage:
    """Result of fetching and cleaning one URL."""

    text: str = ""
    title: str | None = None
    published_date: str | None = None
    date_provenance: DateProvenance = "unknown"
    content_kind: str = "html"  # html | text | pdf

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 EvidentiaResearch/0.1"
)


def _extract_clean_text_from_soup(soup: BeautifulSoup, max_chars: int = MAX_PAGE_CHARS) -> str:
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
    return _extract_clean_text_from_soup(soup, max_chars=max_chars)


_PUBLISHED_META_KEYS = (
    ("property", "article:published_time"),
    ("name", "article:published_time"),
    ("property", "og:published_time"),
    ("name", "og:published_time"),
    ("name", "citation_publication_date"),
    ("name", "citation_date"),
    ("name", "dc.date.issued"),
    ("name", "dcterms.issued"),
    ("name", "pubdate"),
    ("name", "publish-date"),
    ("name", "publication_date"),
    ("name", "publishdate"),
    ("itemprop", "datePublished"),
)
_CREATED_META_KEYS = (
    ("name", "dc.date.created"),
    ("name", "dcterms.created"),
    ("itemprop", "dateCreated"),
    ("name", "creation_date"),
)
_MODIFIED_META_KEYS = (
    ("property", "article:modified_time"),
    ("name", "article:modified_time"),
    ("property", "og:updated_time"),
    ("name", "og:updated_time"),
    ("name", "dc.date.modified"),
    ("name", "dcterms.modified"),
    ("name", "last-modified"),
    ("name", "revised"),
    ("itemprop", "dateModified"),
)
_GENERIC_DATE_META_KEYS = (
    ("name", "dc.date"),
    ("name", "dcterms.date"),
    ("name", "date"),
)

_FULL_DATE_RE = re.compile(
    r"^([0-9]{4})([-/.])([0-9]{1,2})\2([0-9]{1,2})(?:[Zz]|(?:[Tt]|[ \t]+)(.+))?$",
    re.ASCII,
)
_TIME_SUFFIX_RE = re.compile(
    r"^([0-9]{1,2}):([0-9]{2})(?::([0-9]{2})(?:\.[0-9]{1,9})?)?"
    r"(?:[ \t]*(?:[Zz]|UTC|GMT|([+-])([0-9]{2})(?::?([0-9]{2}))?))?$",
    re.ASCII | re.IGNORECASE,
)
_YEAR_MONTH_RE = re.compile(r"^([0-9]{4})([-/.])([0-9]{1,2})$", re.ASCII)
_PDF_DATE_RE = re.compile(
    r"^D:([0-9]{4})([0-9]{2})(?:([0-9]{2})(?:([0-9]{2})(?:([0-9]{2})(?:([0-9]{2}))?)?)?)?"
    r"(?:([Zz])|([+-])([0-9]{2})(?:'?([0-9]{2})'?)?)?$",
    re.ASCII,
)
_RFC2822_FOUR_DIGIT_YEAR_RE = re.compile(r"\b[0-9]{4}\b", re.ASCII)


def _is_valid_time_suffix(raw_time: str) -> bool:
    m = _TIME_SUFFIX_RE.match(raw_time.strip())
    if not m:
        return False
    hour, minute = int(m.group(1)), int(m.group(2))
    second = int(m.group(3)) if m.group(3) is not None else 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 60):
        return False
    if m.group(4) is not None:
        off_h = int(m.group(5))
        off_m = int(m.group(6)) if m.group(6) is not None else 0
        if not (0 <= off_h <= 23 and 0 <= off_m <= 59):
            return False
    return True


def _validate_calendar_ymd(year: int, month: int, day: int, max_year: int) -> str | None:
    if not (MIN_SUPPORTED_DATE_YEAR <= year <= max_year):
        return None
    try:
        return calendar_date(year, month, day).isoformat()
    except ValueError:
        return None


def normalize_date(raw: str | None, *, now: datetime | None = None) -> str | None:
    """Validate and normalize date metadata to YYYY-MM-DD (or YYYY-MM).

    Supported historical range: Gregorian calendar dates from `MIN_SUPPORTED_DATE_YEAR` (1900)
    through `current_utc_year + 1`. Impossible calendar dates (e.g. Feb 31, non-leap Feb 29,
    century non-leap 1900-02-29), malformed timestamps, and out-of-range years are rejected
    rather than falling back to partial or raw strings.
    """
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or len(text) > 128:
        return None
    ref_now = now if now is not None else datetime.now(timezone.utc)
    max_year = ref_now.year + 1

    # 1. Full YYYY-MM-DD (also allowing consistent / or . separators) with optional valid time suffix.
    m = _FULL_DATE_RE.match(text)
    if m:
        year, month, day = int(m.group(1)), int(m.group(3)), int(m.group(4))
        time_part = m.group(5)
        if time_part is not None and not _is_valid_time_suffix(time_part):
            return None
        return _validate_calendar_ymd(year, month, day, max_year)

    # 2. Explicit year-month only (YYYY-MM / YYYY/MM / YYYY.MM), never a prefix of a bad full date.
    m = _YEAR_MONTH_RE.match(text)
    if m:
        year, month = int(m.group(1)), int(m.group(3))
        if MIN_SUPPORTED_DATE_YEAR <= year <= max_year and 1 <= month <= 12:
            return f"{year:04d}-{month:02d}"
        return None

    # 3. PDF metadata date format: D:YYYYMM[DD[HH[mm[SS[Z|[+-]HH'mm']]]]]
    if text.startswith("D:"):
        m = _PDF_DATE_RE.match(text)
        if not m:
            return None
        year, month = int(m.group(1)), int(m.group(2))
        day_s, hour_s, min_s, sec_s = m.group(3), m.group(4), m.group(5), m.group(6)
        if m.group(8) is not None:
            off_h = int(m.group(9))
            off_m = int(m.group(10)) if m.group(10) is not None else 0
            if not (0 <= off_h <= 23 and 0 <= off_m <= 59):
                return None
        if hour_s is not None and not (0 <= int(hour_s) <= 23):
            return None
        if min_s is not None and not (0 <= int(min_s) <= 59):
            return None
        if sec_s is not None and not (0 <= int(sec_s) <= 60):
            return None
        if day_s is not None:
            return _validate_calendar_ymd(year, month, int(day_s), max_year)
        if MIN_SUPPORTED_DATE_YEAR <= year <= max_year and 1 <= month <= 12:
            return f"{year:04d}-{month:02d}"
        return None

    # 4. RFC 2822 / HTTP-date strings with an explicit 4-digit year (e.g. "Mon, 14 Nov 2025 10:00:00 GMT").
    if _RFC2822_FOUR_DIGIT_YEAR_RE.search(text):
        try:
            dt = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
        return _validate_calendar_ymd(dt.year, dt.month, dt.day, max_year)

    return None


def coerce_date_provenance(raw: str | None) -> DateProvenance:
    """Return a validated `DateProvenance` token, defaulting unrecognized values to `'unknown'`."""
    if isinstance(raw, str) and raw in VALID_DATE_PROVENANCES:
        return raw  # type: ignore[return-value]
    return "unknown"


def select_preferred_date(
    candidates: list[tuple[str | None, DateProvenance | None]],
    *,
    now: datetime | None = None,
) -> ExtractedDate:
    """Choose the highest-provenance valid calendar date without ever keeping invalid raw strings.

    Precedence: `published` > `created` > `modified` > `unknown`. Ties keep the first valid candidate.
    """
    best_date: str | None = None
    best_prov: DateProvenance = "unknown"
    best_rank = -1

    for raw_date, raw_prov in candidates:
        valid = normalize_date(raw_date, now=now)
        if valid is None:
            continue
        prov = coerce_date_provenance(raw_prov)
        rank = _DATE_PROVENANCE_RANK[prov]
        if rank > best_rank:
            best_date = valid
            best_prov = prov
            best_rank = rank

    if best_date is None:
        return ExtractedDate(date=None, provenance="unknown")
    return ExtractedDate(date=best_date, provenance=best_prov)


def _json_ld_dates_by_key(node: object, keys: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    if isinstance(node, dict):
        for key in keys:
            val = node.get(key)
            if isinstance(val, str):
                found.append(val)
        for val in node.values():
            if isinstance(val, (dict, list)):
                found.extend(_json_ld_dates_by_key(val, keys))
    elif isinstance(node, list):
        for item in node:
            found.extend(_json_ld_dates_by_key(item, keys))
    return found


def _parse_json_ld_blocks(soup: BeautifulSoup) -> list[object]:
    blocks: list[object] = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"})[:6]:
        raw = script.string or script.get_text() or ""
        if not raw.strip() or len(raw) > 200_000:
            continue
        try:
            blocks.append(json.loads(raw))
        except (ValueError, TypeError):
            continue
    return blocks


def _time_tag_provenance(tag: object) -> DateProvenance:
    itemprop = str(getattr(tag, "get", lambda *_: "")("itemprop") or "").strip().lower()
    prop = str(getattr(tag, "get", lambda *_: "")("property") or "").strip().lower()
    if itemprop == "datepublished" or prop in {"article:published_time", "og:published_time"}:
        return "published"
    if itemprop == "datecreated":
        return "created"
    if itemprop == "datemodified" or prop in {"article:modified_time", "og:updated_time"}:
        return "modified"
    return "unknown"


def _first_valid_meta_date(
    soup: BeautifulSoup,
    keys: tuple[tuple[str, str], ...],
    *,
    now: datetime | None = None,
) -> str | None:
    for attr, key in keys:
        for tag in soup.find_all("meta", attrs={attr: re.compile(f"^{re.escape(key)}$", re.IGNORECASE)}):
            content = tag.get("content")
            if isinstance(content, str):
                valid = normalize_date(content, now=now)
                if valid:
                    return valid
    return None


def _first_valid_json_ld_date(
    blocks: list[object],
    keys: tuple[str, ...],
    *,
    now: datetime | None = None,
) -> str | None:
    for block in blocks:
        for candidate in _json_ld_dates_by_key(block, keys):
            valid = normalize_date(candidate, now=now)
            if valid:
                return valid
    return None


def _first_valid_time_tag_date(
    time_tags: list[object],
    target_provenance: DateProvenance,
    *,
    now: datetime | None = None,
) -> str | None:
    for tag in time_tags:
        if _time_tag_provenance(tag) != target_provenance:
            continue
        raw = getattr(tag, "get", lambda *_: None)("datetime")
        if isinstance(raw, str):
            valid = normalize_date(raw, now=now)
            if valid:
                return valid
    return None


def _extract_date_metadata_from_soup(
    soup: BeautifulSoup,
    *,
    now: datetime | None = None,
) -> ExtractedDate:
    json_ld_blocks = _parse_json_ld_blocks(soup)
    time_tags = list(soup.find_all("time", attrs={"datetime": True}))

    tiers: tuple[tuple[DateProvenance, tuple[tuple[str, str], ...], tuple[str, ...]], ...] = (
        ("published", _PUBLISHED_META_KEYS, ("datePublished",)),
        ("created", _CREATED_META_KEYS, ("dateCreated", "uploadDate")),
        ("modified", _MODIFIED_META_KEYS, ("dateModified",)),
        ("unknown", _GENERIC_DATE_META_KEYS, ()),
    )

    for provenance, meta_keys, json_ld_keys in tiers:
        date = _first_valid_meta_date(soup, meta_keys, now=now)
        if date:
            return ExtractedDate(date=date, provenance=provenance)
        if json_ld_keys:
            date = _first_valid_json_ld_date(json_ld_blocks, json_ld_keys, now=now)
            if date:
                return ExtractedDate(date=date, provenance=provenance)
        date = _first_valid_time_tag_date(time_tags, provenance, now=now)
        if date:
            return ExtractedDate(date=date, provenance=provenance)

    return ExtractedDate(date=None, provenance="unknown")


def extract_date_metadata(html: str, *, now: datetime | None = None) -> ExtractedDate:
    """Detect a page's date metadata with explicit provenance and provenance-first precedence.

    Precedence across HTML `<meta>`, JSON-LD, and `<time>` elements:
    1. `published` (`article:published_time`, `datePublished`, `citation_publication_date`, ...)
    2. `created` (`dc.date.created`, JSON-LD `dateCreated`/`uploadDate`, ...)
    3. `modified` (`article:modified_time`, `og:updated_time`, JSON-LD `dateModified`, ...)
    4. `unknown` (generic `<meta name="date">`/`dc.date` or unqualified `<time datetime="...">`)
    """
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return ExtractedDate(date=None, provenance="unknown")
    return _extract_date_metadata_from_soup(soup, now=now)


def extract_published_date(html: str) -> str | None:
    """Detect a page's normalized date string from meta tags, JSON-LD, or <time> elements."""
    return extract_date_metadata(html).date


def _extract_page_title_from_soup(soup: BeautifulSoup) -> str | None:
    for attr, key in (
        ("name", "citation_title"),
        ("property", "og:title"),
        ("name", "og:title"),
        ("name", "twitter:title"),
    ):
        tag = soup.find("meta", attrs={attr: re.compile(f"^{re.escape(key)}$", re.IGNORECASE)})
        if tag:
            raw = tag.get("content")
            if isinstance(raw, str):
                cleaned = " ".join(sanitize_untrusted_text(raw, max_chars=300).split())
                if cleaned:
                    return cleaned

    if soup.title and soup.title.string:
        cleaned = " ".join(sanitize_untrusted_text(str(soup.title.string), max_chars=300).split())
        if cleaned:
            return cleaned

    main = soup.find("article") or soup.find("main") or soup.body or soup
    h1 = main.find("h1") if main else None
    if h1 is not None:
        cleaned = " ".join(sanitize_untrusted_text(h1.get_text(" ", strip=True), max_chars=300).split())
        if cleaned:
            return cleaned
    return None


def extract_page_title(html: str) -> str | None:
    """Extract the article's own title from HTML metadata, `<title>`, or primary `<h1>`."""
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return None
    return _extract_page_title_from_soup(soup)


def _extract_html_bundle(
    raw_text: str,
    max_chars: int = MAX_PAGE_CHARS,
    *,
    stop_check: Callable[[], bool] | None = None,
) -> tuple[str, str | None, ExtractedDate]:
    """Parse HTML metadata and readable text in one worker-thread pass without redundant parses."""
    def _should_stop() -> bool:
        return _worker_stopped() or (stop_check is not None and stop_check())

    if _should_stop():
        return "", None, ExtractedDate(date=None, provenance="unknown")
    title: str | None = None
    extracted_date = ExtractedDate(date=None, provenance="unknown")
    try:
        soup = BeautifulSoup(raw_text, "html.parser")
    except Exception:
        soup = None
    if _should_stop():
        return "", None, ExtractedDate(date=None, provenance="unknown")
    if soup is not None:
        title = _extract_page_title_from_soup(soup)
        extracted_date = _extract_date_metadata_from_soup(soup)

    extracted: str | None = None
    if _should_stop():
        return "", None, ExtractedDate(date=None, provenance="unknown")
    try:
        import trafilatura  # type: ignore

        candidate = trafilatura.extract(raw_text, include_comments=False, include_tables=True)
        if candidate and len(candidate.strip()) > 150:
            extracted = candidate.strip()[:max_chars]
    except Exception:
        extracted = None

    if _should_stop():
        return "", None, ExtractedDate(date=None, provenance="unknown")
    if extracted is None:
        extracted = _extract_clean_text_from_soup(
            soup if soup is not None else BeautifulSoup(raw_text, "html.parser"),
            max_chars=max_chars,
        )

    clean_text = sanitize_untrusted_text(extracted, max_chars=max_chars)
    return clean_text, title, extracted_date


def _extract_pdf_bundle(
    data: bytes,
    *,
    max_pages: int = MAX_PDF_PAGES,
    stop_check: Callable[[], bool] | None = None,
    deadline: float | None = None,
) -> tuple[str, str | None, ExtractedDate]:
    """Extract plain text, PDF `/Title` metadata, and date metadata (`created`/`modified`/`unknown`)."""
    def _should_stop() -> bool:
        if _worker_stopped():
            return True
        if stop_check is not None and stop_check():
            return True
        if deadline is not None and time.monotonic() >= deadline:
            return True
        return False

    if _should_stop():
        return "", None, ExtractedDate(date=None, provenance="unknown")
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        return "", None, ExtractedDate(date=None, provenance="unknown")

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted or _should_stop():
            return "", None, ExtractedDate(date=None, provenance="unknown")
        pages: list[str] = []
        for page in reader.pages[:max_pages]:
            if _should_stop():
                return "", None, ExtractedDate(date=None, provenance="unknown")
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                continue
        if _should_stop():
            return "", None, ExtractedDate(date=None, provenance="unknown")
        extracted_date = ExtractedDate(date=None, provenance="unknown")
        pdf_title: str | None = None
        try:
            meta = reader.metadata
            if meta is not None:
                raw_title = meta.get("/Title")
                if raw_title is not None:
                    cleaned_title = " ".join(sanitize_untrusted_text(str(raw_title), max_chars=300).split())
                    pdf_title = cleaned_title or None
                created_raw = meta.get("/CreationDate")
                mod_raw = meta.get("/ModDate")
                extracted_date = select_preferred_date([
                    (str(created_raw) if created_raw is not None else None, "created"),
                    (str(mod_raw) if mod_raw is not None else None, "modified"),
                ])
        except Exception:
            extracted_date = ExtractedDate(date=None, provenance="unknown")
            pdf_title = None
    except Exception:
        return "", None, ExtractedDate(date=None, provenance="unknown")

    # Re-flow hard-wrapped PDF lines into paragraphs and repair hyphenated line breaks
    text = "\n".join(pages)
    text = re.sub(r"-\n(?=[a-z])", "", text)
    text = re.sub(r"(?<![.!?:])\n(?=[a-z0-9(])", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), pdf_title, extracted_date


def extract_pdf_content(data: bytes, *, max_pages: int = MAX_PDF_PAGES) -> tuple[str, ExtractedDate]:
    """Extract plain text and date metadata (`created`/`modified`/`unknown`) from a PDF."""
    text, _, extracted_date = _extract_pdf_bundle(data, max_pages=max_pages)
    return text, extracted_date


def extract_text_from_pdf(data: bytes, *, max_pages: int = MAX_PDF_PAGES) -> tuple[str, str | None]:
    """Extract plain text (and creation/modification date) from a PDF using optional `pypdf`."""
    text, extracted_date = extract_pdf_content(data, max_pages=max_pages)
    return text, extracted_date.date


def _looks_like_pdf(url: str, content_type: str) -> bool:
    if "application/pdf" in content_type:
        return True
    return "octet-stream" in content_type and url.lower().split("?", 1)[0].endswith(".pdf")


async def _read_capped(
    resp: httpx.Response,
    limit: int,
    *,
    cancel_event: threading.Event | None = None,
) -> bytes:
    """Stream a response body with a strict byte cap to prevent memory exhaustion."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.aiter_bytes():
        raise_if_cancelled(cancel_event)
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


async def fetch_and_extract_page(
    url: str,
    timeout: float = 12.0,
    *,
    cancel_event: threading.Event | None = None,
) -> FetchedPage:
    """Fetch public HTML, plain text or PDF with pinned DNS, bounded redirects and body size."""
    effective_cancel = cancel_event or current_cancel_event()
    raise_if_cancelled(effective_cancel)
    current_url = url
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,text/plain,application/pdf;q=0.9",
        "Accept-Encoding": "identity",
    }
    try:
        for _ in range(MAX_REDIRECT_HOPS + 1):
            raise_if_cancelled(effective_cancel)
            # Canonicalize using the same HTTP parser used for the eventual request.
            checked = validate_public_url_syntax(current_url)
            if checked is None:
                return FetchedPage()
            logical_url = httpx.URL(checked)
            resolved = await asyncio.wait_for(resolve_public_url(str(logical_url)), timeout)
            if resolved is None:
                return FetchedPage()
            async with _pinned_get(logical_url, resolved[1], timeout, headers) as resp:
                raise_if_cancelled(effective_cancel)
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
                    data = await _read_capped(
                        resp, MAX_PDF_FETCH_BYTES, cancel_event=effective_cancel
                    )
                    raise_if_cancelled(effective_cancel)
                    local_stop = threading.Event()
                    pdf_timeout = max(_PDF_EXTRACT_MIN_TIMEOUT, timeout * 2)
                    deadline = time.monotonic() + pdf_timeout

                    def _pdf_stopped() -> bool:
                        return local_stop.is_set() or is_cancelled(effective_cancel)

                    try:
                        text, pdf_title, extracted_date = await asyncio.wait_for(
                            _run_in_extract_executor(
                                _extract_pdf_bundle,
                                data,
                                stop_check=_pdf_stopped,
                                deadline=deadline,
                            ),
                            timeout=pdf_timeout,
                        )
                    except (asyncio.CancelledError, asyncio.TimeoutError):
                        local_stop.set()
                        raise
                    raise_if_cancelled(effective_cancel)
                    return FetchedPage(
                        text=sanitize_untrusted_text(text, max_chars=MAX_PAGE_CHARS),
                        title=pdf_title,
                        published_date=extracted_date.date,
                        date_provenance=extracted_date.provenance,
                        content_kind="pdf",
                    )

                if (
                    "text/plain" not in content_type
                    and "html" not in content_type
                    and "xml" not in content_type
                ):
                    return FetchedPage()

                raw = await _read_capped(resp, MAX_FETCH_BYTES, cancel_event=effective_cancel)
                raise_if_cancelled(effective_cancel)
                raw_text = raw.decode(resp.encoding or "utf-8", errors="replace")
                if "text/plain" in content_type:
                    return FetchedPage(
                        text=sanitize_untrusted_text(raw_text.strip(), max_chars=MAX_PAGE_CHARS),
                        content_kind="text",
                    )
                local_html_stop = threading.Event()

                def _html_stopped() -> bool:
                    return local_html_stop.is_set() or is_cancelled(effective_cancel)

                try:
                    clean_text, page_title, extracted_date = await _run_in_extract_executor(
                        _extract_html_bundle,
                        raw_text,
                        MAX_PAGE_CHARS,
                        stop_check=_html_stopped,
                    )
                except asyncio.CancelledError:
                    local_html_stop.set()
                    raise
                raise_if_cancelled(effective_cancel)
                return FetchedPage(
                    text=clean_text,
                    title=page_title,
                    published_date=extracted_date.date,
                    date_provenance=extracted_date.provenance,
                    content_kind="html",
                )
        return FetchedPage()
    except asyncio.CancelledError:
        raise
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
