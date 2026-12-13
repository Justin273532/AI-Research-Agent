"""Clean HTML content extraction and deterministic verbatim quote receipt verifier."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from urllib.parse import urljoin
from bs4 import BeautifulSoup
import httpx

from evidentia.security import (
    MAX_FETCH_BYTES,
    MAX_REDIRECT_HOPS,
    sanitize_untrusted_text,
    validate_public_url_for_fetch,
)

NEGATION_TOKENS = frozenset({
    "not", "no", "never", "neither", "nor", "cannot", "cant", "dont", "doesnt",
    "didnt", "isnt", "arent", "wasnt", "werent", "wont", "wouldnt", "shouldnt",
    "couldnt", "unlikely", "without", "none", "false",
})

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 EvidentiaResearch/0.1"
)


def extract_clean_text_from_html(html: str, max_chars: int = 12000) -> str:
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


async def fetch_and_extract_url(url: str, timeout: float = 12.0) -> str:
    """Fetch a public URL safely with per-hop SSRF validation and a strict byte limit."""
    current_url = await validate_public_url_for_fetch(url)
    if current_url is None:
        return ""

    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,text/plain"}
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, headers=headers) as client:
            for _ in range(MAX_REDIRECT_HOPS + 1):
                async with client.stream("GET", current_url) as resp:
                    if resp.status_code in {301, 302, 303, 307, 308}:
                        location = resp.headers.get("location")
                        if not location:
                            return ""
                        next_candidate = urljoin(current_url, location)
                        validated_next = await validate_public_url_for_fetch(next_candidate)
                        if validated_next is None:
                            return ""
                        current_url = validated_next
                        continue

                    if resp.status_code >= 400:
                        return ""

                    content_type = (resp.headers.get("content-type") or "").lower()
                    if (
                        "text/plain" not in content_type
                        and "html" not in content_type
                        and "xml" not in content_type
                    ):
                        return ""

                    # Enforce strict streaming byte limit to prevent memory exhaustion DoS
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in resp.aiter_bytes():
                        total += len(chunk)
                        if total > MAX_FETCH_BYTES:
                            chunks.append(chunk[: max(0, MAX_FETCH_BYTES - (total - len(chunk)))])
                            break
                        chunks.append(chunk)

                    raw_text = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
                    if "text/plain" in content_type:
                        return sanitize_untrusted_text(raw_text.strip(), max_chars=12000)
                    return sanitize_untrusted_text(extract_clean_text_from_html(raw_text), max_chars=12000)
            return ""
    except Exception:
        return ""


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
