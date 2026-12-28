"""Free, keyless specialist connectors: Wikipedia, arXiv, and Hacker News (Algolia).

Why specialist connectors matter:
Generic web search is saturated with SEO blogs. Pulling directly from Wikipedia (baseline),
arXiv (primary research papers), and Hacker News (critical practitioner debates) gives
EVIDENTIA dramatically richer evidence—and fuels the Adversarial Skeptic!
"""

from __future__ import annotations

import asyncio
import html
import re
from typing import Any
from urllib.parse import quote
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
import httpx

from evidentia.models.schemas import DateProvenance, SearchResult
from evidentia.retrieval.base import BaseSearchConnector, extract_domain, is_safe_http_url
from evidentia.retrieval.extractor import normalize_date
from evidentia.security import is_safe_xml_payload, sanitize_untrusted_text

USER_AGENT = "EvidentiaResearchBot/0.1 (+https://github.com/Justin273532/AI-Research-Agent)"

# Official MediaWiki TextExtracts API limits (https://www.mediawiki.org/wiki/Extension:TextExtracts/en#API):
# - `exchars` valid range is 1..1200.
# - Multi-title extracts require `exintro=1` and allow at most `exlimit=20` per request.
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_MAX_EXCHARS = 1200
WIKIPEDIA_MAX_EXLIMIT = 20
WIKIPEDIA_FALLBACK_CONCURRENCY = 2
WIKIPEDIA_MAX_FALLBACK_REQUESTS = 5

_ARXIV_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "in", "into", "is", "it", "of", "on", "or", "that", "the",
    "their", "this", "to", "today", "vs", "was", "what", "when", "where", "which",
    "who", "why", "with",
})


def build_arxiv_search_query(raw_query: str, max_terms: int = 6) -> str:
    """Convert a natural-language query into a valid arXiv API boolean search expression."""
    tokens = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)?", raw_query)
    seen: set[str] = set()
    terms: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if len(low) < 2 or low in _ARXIV_STOPWORDS or low in seen:
            continue
        seen.add(low)
        terms.append(tok)
        if len(terms) >= max_terms:
            break
    if not terms:
        cleaned = re.sub(r"[^A-Za-z0-9\s\-]", " ", raw_query).strip()
        fallback = cleaned.split()[:3]
        terms = fallback or ["science"]
    return " AND ".join(f"all:{t}" for t in terms)


def _strip_html_comment(raw_html: str) -> str:
    if not raw_html:
        return ""
    unescaped = html.unescape(raw_html)
    soup = BeautifulSoup(unescaped, "html.parser")
    return sanitize_untrusted_text(" ".join(soup.get_text(" ", strip=True).split()), max_chars=2000)


def _clean_wikipedia_text(
    raw_text: str,
    *,
    is_html: bool = False,
    max_chars: int = WIKIPEDIA_MAX_EXCHARS,
) -> str:
    """Clean and sanitize Wikipedia search snippets (HTML) or plain-text intro extracts."""
    if not raw_text:
        return ""
    if is_html:
        unescaped = html.unescape(raw_text)
        soup = BeautifulSoup(unescaped, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        plain = " ".join(soup.get_text().split())
    else:
        plain = raw_text
    return sanitize_untrusted_text(plain, max_chars=max_chars).strip()


def _extract_mediawiki_error(payload: Any) -> str | None:
    """Return an error summary when a MediaWiki HTTP 200 payload contains an API-level error."""
    if not isinstance(payload, dict):
        return "invalid_json_object"
    err = payload.get("error")
    if isinstance(err, dict):
        code = str(err.get("code") or "api_error").strip()
        info = str(err.get("info") or "").strip()
        return f"{code}: {info}" if info else code
    if err:
        return str(err)
    errors = payload.get("errors")
    if isinstance(errors, list) and errors:
        first = errors[0]
        if isinstance(first, dict):
            return str(first.get("code") or first.get("text") or "api_error")
        return str(first)
    return None


def _has_mediawiki_pages(payload: Any) -> bool:
    """Return True iff `payload` is a non-error MediaWiki response containing `query.pages`."""
    if _extract_mediawiki_error(payload) is not None:
        return False
    query_obj = payload.get("query")
    return isinstance(query_obj, dict) and isinstance(query_obj.get("pages"), (dict, list))


def _resolve_mediawiki_extracts(
    query_obj: dict[str, Any],
) -> tuple[dict[str, tuple[str, str]], dict[int, tuple[str, str]]]:
    """Parse MediaWiki `query` pages, normalized titles, and redirects into extract/URL lookups."""
    by_title: dict[str, tuple[str, str]] = {}
    by_pageid: dict[int, tuple[str, str]] = {}

    pages = query_obj.get("pages", {})
    if isinstance(pages, dict):
        page_iter = pages.values()
    elif isinstance(pages, list):
        page_iter = pages
    else:
        page_iter = ()

    for page in page_iter:
        if not isinstance(page, dict) or ("missing" in page and page.get("missing") is not False):
            continue
        p_title = str(page.get("title") or "").strip()
        extract = _clean_wikipedia_text(str(page.get("extract") or ""), max_chars=WIKIPEDIA_MAX_EXCHARS)
        raw_url = str(page.get("fullurl") or "").strip()
        full_url = raw_url if (raw_url and is_safe_http_url(raw_url)) else ""
        entry = (extract, full_url)
        if p_title:
            by_title[p_title] = entry
        pageid = page.get("pageid")
        if isinstance(pageid, int) and pageid > 0:
            by_pageid[pageid] = entry

    # Follow MediaWiki `normalized` and `redirects` chains so original search titles resolve.
    alias_to_target: dict[str, str] = {}
    for key in ("normalized", "redirects"):
        mappings = query_obj.get(key)
        if not isinstance(mappings, list):
            continue
        for item in mappings:
            if not isinstance(item, dict):
                continue
            src = str(item.get("from") or "").strip()
            dst = str(item.get("to") or "").strip()
            if src and dst:
                alias_to_target[src] = dst

    for src in list(alias_to_target):
        cur = src
        visited: set[str] = set()
        while cur in alias_to_target and cur not in visited:
            visited.add(cur)
            cur = alias_to_target[cur]
        if cur in by_title and src not in by_title:
            by_title[src] = by_title[cur]

    return by_title, by_pageid


class WikipediaConnector(BaseSearchConnector):
    """Free Wikipedia MediaWiki Search + Intro Extract API (0 API keys required).

    Uses documented MediaWiki TextExtracts parameters (`exintro=1`, `explaintext=1`,
    `exchars<=1200`, `exlimit<=20`) so multi-title batches return intro extracts for all
    hits, falls back with bounded concurrency on partial batch responses, preserves sanitized
    search snippets on extract failure, and labels intro extracts explicitly rather than as
    full-page text.
    """

    name = "wikipedia"

    def __init__(
        self,
        timeout: float = 12.0,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        fallback_concurrency: int = WIKIPEDIA_FALLBACK_CONCURRENCY,
        max_fallback_requests: int = WIKIPEDIA_MAX_FALLBACK_REQUESTS,
    ) -> None:
        self.timeout = timeout
        self._transport = transport
        self.fallback_concurrency = max(1, min(int(fallback_concurrency), 4))
        self.max_fallback_requests = max(0, min(int(max_fallback_requests), WIKIPEDIA_MAX_EXLIMIT))

    def _build_intro_extract_params(self, titles: list[str]) -> dict[str, Any]:
        return {
            "action": "query",
            "prop": "extracts|info",
            "exintro": 1,
            "explaintext": 1,
            "exchars": WIKIPEDIA_MAX_EXCHARS,
            "exlimit": max(1, min(len(titles), WIKIPEDIA_MAX_EXLIMIT)),
            "inprop": "url",
            "redirects": 1,
            "titles": "|".join(titles),
            "format": "json",
        }

    async def _fetch_single_intro_fallback(
        self,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        title: str,
    ) -> tuple[str, dict[str, tuple[str, str]], dict[int, tuple[str, str]]]:
        async with sem:
            try:
                resp = await client.get(
                    WIKIPEDIA_API_URL,
                    params=self._build_intro_extract_params([title]),
                )
                if resp.status_code != 200:
                    return title, {}, {}
                payload = resp.json()
                if not _has_mediawiki_pages(payload):
                    return title, {}, {}
                by_title, by_pageid = _resolve_mediawiki_extracts(payload["query"])
                return title, by_title, by_pageid
            except Exception:
                return title, {}, {}

    async def search(self, query: str, max_results: int = 3) -> list[SearchResult]:
        if max_results <= 0:
            return []
        srlimit = max(1, min(int(max_results), WIKIPEDIA_MAX_EXLIMIT))
        headers = {"User-Agent": USER_AGENT}
        search_params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": srlimit,
            "format": "json",
        }
        client_kwargs: dict[str, Any] = {"timeout": self.timeout, "headers": headers}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            resp = await client.get(WIKIPEDIA_API_URL, params=search_params)
            resp.raise_for_status()
            payload = resp.json()
            mw_error = _extract_mediawiki_error(payload)
            if mw_error is not None:
                raise RuntimeError(f"Wikipedia API error: {mw_error}")
            raw_hits = payload.get("query", {}).get("search", []) if isinstance(payload, dict) else []

            # Preserve search order, pageid, and sanitized search snippet for every unique hit.
            entries: list[tuple[str, int | None, str]] = []
            seen_titles: set[str] = set()
            for hit in raw_hits:
                if not isinstance(hit, dict):
                    continue
                raw_title = str(hit.get("title") or "").strip()
                if not raw_title or raw_title in seen_titles:
                    continue
                seen_titles.add(raw_title)
                pageid = hit.get("pageid") if isinstance(hit.get("pageid"), int) else None
                search_snippet = _clean_wikipedia_text(
                    str(hit.get("snippet") or ""),
                    is_html=True,
                    max_chars=WIKIPEDIA_MAX_EXCHARS,
                )
                entries.append((raw_title, pageid, search_snippet))
                if len(entries) >= srlimit:
                    break

            if not entries:
                return []

            titles = [title for title, _, _ in entries]
            by_title: dict[str, tuple[str, str]] = {}
            by_pageid: dict[int, tuple[str, str]] = {}
            batch_succeeded = False
            try:
                ex_resp = await client.get(
                    WIKIPEDIA_API_URL,
                    params=self._build_intro_extract_params(titles),
                )
                if ex_resp.status_code == 200:
                    ex_payload = ex_resp.json()
                    if _has_mediawiki_pages(ex_payload):
                        by_title, by_pageid = _resolve_mediawiki_extracts(ex_payload["query"])
                        batch_succeeded = True
            except Exception:
                batch_succeeded = False

            # If a valid batch response omitted extracts for some titles (e.g. continuation/truncation),
            # run bounded per-title intro fallbacks without hammering a failing endpoint.
            if batch_succeeded and self.max_fallback_requests > 0:
                missing_titles: list[str] = []
                for title, pageid, _ in entries:
                    ext, _ = by_title.get(title) or (by_pageid.get(pageid) if pageid is not None else None) or ("", "")
                    if not ext:
                        missing_titles.append(title)
                if missing_titles:
                    sem = asyncio.Semaphore(self.fallback_concurrency)
                    fallback_targets = missing_titles[: self.max_fallback_requests]
                    fallback_results = await asyncio.gather(
                        *[self._fetch_single_intro_fallback(client, sem, t) for t in fallback_targets]
                    )
                    for _, fb_titles, fb_pageids in fallback_results:
                        for t_key, val in fb_titles.items():
                            prev_ext, prev_url = by_title.get(t_key, ("", ""))
                            by_title[t_key] = (val[0] or prev_ext, val[1] or prev_url)
                        for pid_key, val in fb_pageids.items():
                            prev_ext, prev_url = by_pageid.get(pid_key, ("", ""))
                            by_pageid[pid_key] = (val[0] or prev_ext, val[1] or prev_url)

            results: list[SearchResult] = []
            for raw_title, pageid, search_snippet in entries:
                slug = quote(raw_title.replace(" ", "_"), safe="")
                default_url = f"https://en.wikipedia.org/wiki/{slug}"
                t_ext, t_url = by_title.get(raw_title, ("", ""))
                p_ext, p_url = by_pageid.get(pageid, ("", "")) if pageid is not None else ("", "")
                extract = t_ext or p_ext
                page_url = t_url or p_url or default_url
                safe_title = sanitize_untrusted_text(raw_title, max_chars=300).strip() or raw_title

                if extract:
                    # Intro extracts are explicitly labeled via `content_kind="intro_extract"` with
                    # `raw_content=None` so hydration fetches the actual full page or keeps excerpt-only provenance.
                    results.append(
                        SearchResult(
                            title=f"{safe_title} — Wikipedia",
                            url=page_url,
                            snippet=extract,
                            provider=self.name,
                            raw_content=None,
                            content_kind="intro_extract",
                            score=0.75,
                        )
                    )
                else:
                    results.append(
                        SearchResult(
                            title=f"{safe_title} — Wikipedia",
                            url=page_url,
                            snippet=search_snippet,
                            provider=self.name,
                            raw_content=None,
                            content_kind="search_snippet",
                            score=0.75,
                        )
                    )
            return results


class ArxivConnector(BaseSearchConnector):
    """Free arXiv Atom XML API for primary scientific & AI papers (0 API keys required)."""

    name = "arxiv"

    def __init__(self, timeout: float = 15.0) -> None:
        self.timeout = timeout

    async def search(self, query: str, max_results: int = 3) -> list[SearchResult]:
        params = {
            "search_query": build_arxiv_search_query(query),
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        headers = {"User-Agent": USER_AGENT}
        async with httpx.AsyncClient(timeout=self.timeout, headers=headers) as client:
            resp = await client.get("https://export.arxiv.org/api/query", params=params)
            resp.raise_for_status()

        if not is_safe_xml_payload(resp.text):
            return []
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        results: list[SearchResult] = []

        for entry in root.findall("atom:entry", ns):
            title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
            summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
            url = (entry.findtext("atom:id", "", ns) or "").strip()
            published = normalize_date((entry.findtext("atom:published", "", ns) or "").strip())
            date_provenance: DateProvenance = "published" if published else "unknown"
            if not url or not title:
                continue
            authors = [
                a.findtext("atom:name", "", ns) or ""
                for a in entry.findall("atom:author", ns)[:4]
            ]
            author_line = f"Authors: {', '.join(a for a in authors if a)}. " if authors else ""
            full_abstract = f"{title}\nPublished: {published or 'unknown'}\n{author_line}\nAbstract: {summary}"

            results.append(
                SearchResult(
                    title=f"[arXiv] {title}",
                    url=url,
                    snippet=summary[:400],
                    provider=self.name,
                    published_date=published,
                    date_provenance=date_provenance,
                    raw_content=full_abstract,
                    score=0.9,
                )
            )
        return results


class HackerNewsConnector(BaseSearchConnector):
    """Free Hacker News Algolia API — surfaces practitioner critiques & top comments."""

    name = "hackernews"

    def __init__(self, timeout: float = 12.0) -> None:
        self.timeout = timeout

    async def _fetch_top_comments(
        self,
        client: httpx.AsyncClient,
        story_id: str,
        max_comments: int = 6,
    ) -> list[str]:
        if not story_id:
            return []
        try:
            resp = await client.get(
                "https://hn.algolia.com/api/v1/search",
                params={
                    "tags": f"comment,story_{story_id}",
                    "hitsPerPage": max_comments,
                },
            )
            if resp.status_code != 200:
                return []
            comments: list[str] = []
            for item in resp.json().get("hits", []):
                author = item.get("author") or "practitioner"
                cleaned = _strip_html_comment(item.get("comment_text") or "")
                if len(cleaned) >= 40:
                    comments.append(f"[{author}]: {cleaned[:900]}")
            return comments
        except Exception:
            return []

    async def search(self, query: str, max_results: int = 3) -> list[SearchResult]:
        params = {
            "query": query,
            "tags": "story",
            "hitsPerPage": max_results,
        }
        headers = {"User-Agent": USER_AGENT}
        async with httpx.AsyncClient(timeout=self.timeout, headers=headers) as client:
            resp = await client.get("https://hn.algolia.com/api/v1/search", params=params)
            resp.raise_for_status()
            hits = resp.json().get("hits", [])

            comment_lists = await asyncio.gather(
                *[self._fetch_top_comments(client, str(hit.get("objectID") or "")) for hit in hits]
            )

        results: list[SearchResult] = []
        for hit, top_comments in zip(hits, comment_lists):
            title = sanitize_untrusted_text(hit.get("title") or "", max_chars=300).strip()
            object_id = str(hit.get("objectID") or "").strip()
            hn_thread_url = f"https://news.ycombinator.com/item?id={object_id}" if object_id else ""
            raw_linked = (hit.get("url") or "").strip()
            linked_url = raw_linked if (raw_linked and is_safe_http_url(raw_linked)) else ""
            created = normalize_date((hit.get("created_at") or "").strip())
            date_provenance: DateProvenance = "created" if created else "unknown"
            points = hit.get("points") or 0
            comments_count = hit.get("num_comments") or 0
            story_text = _strip_html_comment(hit.get("story_text") or "")

            has_hn_discussion = bool(top_comments or story_text)
            if hn_thread_url and (has_hn_discussion or not linked_url):
                # Community discussion evidence stays strictly bound to the HN thread URL
                # (`news.ycombinator.com`, `COMMUNITY_OPINION`), never to a linked external article.
                snippet = (
                    f"HN Discussion ({points} points, {comments_count} comments): {title}. "
                    f"{story_text[:300]}"
                ).strip()
                raw_parts = [
                    f"Hacker News Discussion: {title}",
                    f"Created: {created or 'unknown'} | Points: {points} | Comments: {comments_count}",
                ]
                if linked_url:
                    raw_parts.append(f"Linked Article: {linked_url}")
                if story_text:
                    raw_parts.append(f"Original Post: {story_text}")
                if top_comments:
                    raw_parts.append("Top Practitioner Comments:\n" + "\n\n".join(top_comments))
                raw_content = "\n\n".join(raw_parts) if (top_comments or len(story_text) > 150) else None
                results.append(
                    SearchResult(
                        title=f"[HN] {title}" if title else f"HN Thread #{object_id}",
                        url=hn_thread_url,
                        snippet=snippet,
                        provider=self.name,
                        published_date=created,
                        date_provenance=date_provenance,
                        raw_content=raw_content,
                        score=min(1.0, 0.35 + (points / 500.0)),
                    )
                )
            elif linked_url:
                # Linked external article discovered via HN: never attach HN submission titles,
                # HN posting dates, or HN commentary as article metadata; hydration fetches the
                # article's own title/date or falls back to neutral title + unknown date.
                linked_domain = extract_domain(linked_url)
                results.append(
                    SearchResult(
                        title=f"Linked article ({linked_domain})",
                        url=linked_url,
                        snippet="",
                        provider=self.name,
                        published_date=None,
                        date_provenance="unknown",
                        raw_content=None,
                        score=min(1.0, 0.35 + (points / 500.0)),
                    )
                )
        return results
