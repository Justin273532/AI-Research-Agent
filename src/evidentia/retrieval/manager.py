"""Multi-source RetrievalManager unifying search connectors, SQLite caching, and page extraction."""

from __future__ import annotations

import asyncio
import time

from evidentia.config import Settings
from evidentia.models.schemas import SearchResult, SourceDocument
from evidentia.retrieval.base import (
    BaseSearchConnector,
    classify_authority_tier,
    extract_domain,
    is_safe_http_url,
)
from evidentia.retrieval.extractor import MAX_PAGE_CHARS, fetch_and_extract_page, normalize_date
from evidentia.retrieval.specialist import ArxivConnector, HackerNewsConnector, WikipediaConnector
from evidentia.retrieval.web_search import DuckDuckGoConnector, TavilyConnector
from evidentia.security import redact_secrets, sanitize_untrusted_text
from evidentia.storage.cache import ResearchCache, canonicalize_url


def rank_search_hits(
    groups: list[list[SearchResult]],
    *,
    max_per_domain: int = 2,
) -> list[SearchResult]:
    """Merge per-query result lists into one ranked list, independent of network timing.

    1. Round-robin across groups (each group is one query+connector, in plan order), so every
       research angle contributes its best hits before any angle contributes its second-best.
    2. Domain diversity: after `max_per_domain` hits from one domain, further hits from it are
       deferred to the end so a single site cannot crowd out independent sources.
    """
    interleaved: list[SearchResult] = []
    depth = 0
    while True:
        added = False
        for group in groups:
            if depth < len(group):
                interleaved.append(group[depth])
                added = True
        if not added:
            break
        depth += 1

    primary: list[SearchResult] = []
    deferred: list[SearchResult] = []
    per_domain: dict[str, int] = {}
    for hit in interleaved:
        if not is_safe_http_url(hit.url):
            continue
        domain = extract_domain(hit.url)
        if per_domain.get(domain, 0) < max_per_domain:
            primary.append(hit)
            per_domain[domain] = per_domain.get(domain, 0) + 1
        else:
            deferred.append(hit)
    return primary + deferred


class SearchExecutionResult:
    """Result bundle from executing one cached-or-live search query."""

    def __init__(
        self,
        provider: str,
        query: str,
        results: list[SearchResult],
        cache_hit: bool,
        duration_ms: int,
        error: str | None = None,
    ) -> None:
        self.provider = provider
        self.query = query
        self.results = results
        self.cache_hit = cache_hit
        self.duration_ms = duration_ms
        self.error = error


class RetrievalManager:
    """Coordinates parallel cached searches across Web, Wikipedia, arXiv, and Hacker News."""

    def __init__(
        self,
        cache: ResearchCache,
        connectors: dict[str, BaseSearchConnector],
        http_timeout: float = 12.0,
    ) -> None:
        self.cache = cache
        self.connectors = connectors
        self.http_timeout = http_timeout

    @classmethod
    def from_settings(cls, settings: Settings, cache: ResearchCache) -> "RetrievalManager":
        connectors: dict[str, BaseSearchConnector] = {
            "duckduckgo": DuckDuckGoConnector(timeout=settings.evidentia_http_timeout),
            "wikipedia": WikipediaConnector(timeout=settings.evidentia_http_timeout),
            "arxiv": ArxivConnector(timeout=settings.evidentia_http_timeout),
            "hackernews": HackerNewsConnector(timeout=settings.evidentia_http_timeout),
        }
        if settings.tavily_api_key.strip():
            connectors["tavily"] = TavilyConnector(
                settings.tavily_api_key, timeout=settings.evidentia_http_timeout
            )
        return cls(cache=cache, connectors=connectors, http_timeout=settings.evidentia_http_timeout)

    def primary_web_provider(self) -> str:
        return "tavily" if "tavily" in self.connectors else "duckduckgo"

    async def search_one(
        self,
        provider: str,
        query: str,
        *,
        max_results: int = 4,
        use_cache: bool = True,
    ) -> SearchExecutionResult:
        start = time.perf_counter()
        connector = self.connectors.get(provider)
        if connector is None:
            return SearchExecutionResult(provider, query, [], False, 0, error=f"Unknown provider: {provider}")

        if use_cache:
            cached = await asyncio.to_thread(self.cache.get_search, provider, query, max_results)
            if cached is not None:
                elapsed = int((time.perf_counter() - start) * 1000)
                return SearchExecutionResult(provider, query, cached, True, elapsed)

        try:
            results = await connector.search(query, max_results=max_results)
            if use_cache and results:
                await asyncio.to_thread(self.cache.set_search, provider, query, max_results, results)
            elapsed = int((time.perf_counter() - start) * 1000)
            return SearchExecutionResult(provider, query, results, False, elapsed)
        except Exception as exc:
            elapsed = int((time.perf_counter() - start) * 1000)
            # Automatic web fallback: if Tavily fails, gracefully try DuckDuckGo!
            if provider == "tavily" and "duckduckgo" in self.connectors:
                fallback = await self.search_one(
                    "duckduckgo", query, max_results=max_results, use_cache=use_cache
                )
                if fallback.error is None:
                    fallback.error = None if fallback.results else "tavily failed; duckduckgo returned no hits"
                return fallback
            return SearchExecutionResult(provider, query, [], False, elapsed, error=redact_secrets(str(exc)))

    async def hydrate_sources(
        self,
        search_results: list[SearchResult],
        *,
        max_sources: int = 10,
        use_cache: bool = True,
        existing_urls: set[str] | None = None,
        start_index: int = 1,
    ) -> tuple[list[SourceDocument], int]:
        """Deduplicate URLs, fetch/clean full article text in parallel, and cache pages."""
        seen = set(existing_urls or set())
        unique_hits: list[SearchResult] = []
        for hit in search_results:
            if not is_safe_http_url(hit.url):
                continue
            canon = canonicalize_url(hit.url)
            if canon in seen:
                continue
            seen.add(canon)
            unique_hits.append(hit)
            if len(unique_hits) >= max_sources:
                break

        page_cache_hits = 0

        async def _hydrate_one(idx: int, hit: SearchResult) -> SourceDocument:
            nonlocal page_cache_hits
            domain = extract_domain(hit.url)
            tier = classify_authority_tier(hit.url, hit.provider)
            from_cache = False
            full_text = ""
            published_date = normalize_date(hit.published_date) or hit.published_date

            if use_cache:
                cached_page = await asyncio.to_thread(self.cache.get_page, hit.url)
                if cached_page is not None:
                    full_text = cached_page["cleaned_text"]
                    published_date = published_date or cached_page.get("published_date")
                    from_cache = True
                    page_cache_hits += 1

            snippet_text = sanitize_untrusted_text(hit.snippet or "", max_chars=MAX_PAGE_CHARS).strip()
            raw_content = sanitize_untrusted_text(hit.raw_content or "", max_chars=MAX_PAGE_CHARS).strip()

            if not full_text:
                # Only cache genuinely retrieved full content. Intro extracts, search snippets,
                # and failed fetches stay in `excerpt` only so `full_text` provenance remains honest.
                cacheable = False
                raw_is_full_page = (
                    len(raw_content) > 150
                    and hit.content_kind not in {"intro_extract", "search_snippet"}
                )
                if raw_is_full_page:
                    full_text = raw_content
                    cacheable = True
                else:
                    page = await fetch_and_extract_page(hit.url, timeout=self.http_timeout)
                    published_date = published_date or page.published_date
                    page_text = (page.text or "").strip()
                    if page_text and len(page_text) > len(snippet_text):
                        full_text = page_text
                        cacheable = True

                if use_cache and cacheable and full_text:
                    await asyncio.to_thread(
                        self.cache.set_page,
                        url=hit.url,
                        title=hit.title,
                        domain=domain,
                        authority_tier=tier,
                        cleaned_text=full_text,
                        published_date=published_date,
                    )

            if full_text:
                if snippet_text:
                    excerpt = snippet_text[:450]
                    excerpt_kind = (
                        "intro_extract" if hit.content_kind == "intro_extract" else "search_snippet"
                    )
                else:
                    excerpt = full_text[:350].strip()[:450]
                    excerpt_kind = None
                doc_content_kind = "full_page"
            else:
                excerpt = (snippet_text or raw_content).strip()[:MAX_PAGE_CHARS]
                if hit.content_kind in {"intro_extract", "search_snippet"}:
                    excerpt_kind = hit.content_kind
                else:
                    excerpt_kind = "search_snippet" if excerpt else None
                doc_content_kind = excerpt_kind
            return SourceDocument(
                source_id=f"S{idx}",
                url=hit.url,
                title=hit.title,
                domain=domain,
                provider=hit.provider,
                authority_tier=tier,
                published_date=published_date,
                excerpt=excerpt,
                full_text=full_text[:MAX_PAGE_CHARS],
                from_cache=from_cache,
                word_count=len((full_text or excerpt).split()),
                content_kind=doc_content_kind,
                excerpt_kind=excerpt_kind,
            )

        docs = await asyncio.gather(
            *[_hydrate_one(start_index + i, hit) for i, hit in enumerate(unique_hits)]
        )
        return list(docs), page_cache_hits
