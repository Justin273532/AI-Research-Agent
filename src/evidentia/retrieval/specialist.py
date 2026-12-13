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
from urllib.parse import quote
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
import httpx

from evidentia.models.schemas import SearchResult
from evidentia.retrieval.base import BaseSearchConnector
from evidentia.security import is_safe_xml_payload, sanitize_untrusted_text

USER_AGENT = "EvidentiaResearchBot/0.1 (+https://github.com/Justin273532/AI-Research-Agent)"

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


class WikipediaConnector(BaseSearchConnector):
    """Free Wikipedia MediaWiki Search + Full Plain-Text Extract API (0 API keys required)."""

    name = "wikipedia"

    def __init__(self, timeout: float = 12.0) -> None:
        self.timeout = timeout

    async def search(self, query: str, max_results: int = 3) -> list[SearchResult]:
        headers = {"User-Agent": USER_AGENT}
        search_params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": max_results,
            "format": "json",
        }
        async with httpx.AsyncClient(timeout=self.timeout, headers=headers) as client:
            resp = await client.get("https://en.wikipedia.org/w/api.php", params=search_params)
            resp.raise_for_status()
            hits = resp.json().get("query", {}).get("search", [])

            titles = [hit.get("title", "") for hit in hits if hit.get("title")]
            if not titles:
                return []

            # Fetch full plain-text article extracts in a single batched API call
            extract_map: dict[str, tuple[str, str]] = {}
            try:
                ex_params = {
                    "action": "query",
                    "prop": "extracts|info",
                    "explaintext": 1,
                    "exchars": 10000,
                    "inprop": "url",
                    "titles": "|".join(titles),
                    "format": "json",
                }
                ex_resp = await client.get("https://en.wikipedia.org/w/api.php", params=ex_params)
                if ex_resp.status_code == 200:
                    pages = ex_resp.json().get("query", {}).get("pages", {})
                    for page in pages.values():
                        p_title = page.get("title", "")
                        if p_title:
                            extract_map[p_title] = (
                                (page.get("extract") or "").strip(),
                                page.get("fullurl") or "",
                            )
            except Exception:
                pass

            results: list[SearchResult] = []
            for title in titles:
                slug = quote(title.replace(" ", "_"), safe="")
                default_url = f"https://en.wikipedia.org/wiki/{slug}"
                extract, full_url = extract_map.get(title, ("", ""))
                page_url = full_url or default_url

                results.append(
                    SearchResult(
                        title=f"{title} — Wikipedia",
                        url=page_url,
                        snippet=extract[:400],
                        provider=self.name,
                        raw_content=extract if len(extract) > 400 else None,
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
            published = (entry.findtext("atom:published", "", ns) or "")[:10] or None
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
            title = hit.get("title") or ""
            object_id = str(hit.get("objectID") or "")
            hn_thread_url = f"https://news.ycombinator.com/item?id={object_id}" if object_id else ""
            linked_url = hit.get("url") or ""
            url = hn_thread_url if (top_comments and hn_thread_url) else (linked_url or hn_thread_url)
            if not url:
                continue
            created = (hit.get("created_at") or "")[:10] or None
            points = hit.get("points") or 0
            comments_count = hit.get("num_comments") or 0
            story_text = _strip_html_comment(hit.get("story_text") or "")
            snippet = (
                f"HN Discussion ({points} points, {comments_count} comments): {title}. "
                f"{story_text[:300]}"
            ).strip()

            raw_parts = [
                f"Hacker News Discussion: {title}",
                f"Date: {created or 'unknown'} | Points: {points} | Comments: {comments_count}",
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
                    url=url,
                    snippet=snippet,
                    provider=self.name,
                    published_date=created,
                    raw_content=raw_content,
                    score=min(1.0, 0.35 + (points / 500.0)),
                )
            )
        return results
