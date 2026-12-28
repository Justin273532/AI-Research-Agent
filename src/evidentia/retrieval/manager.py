"""Multi-source RetrievalManager unifying search connectors, SQLite caching, and page extraction."""

from __future__ import annotations

import asyncio
import time

from evidentia.cancellation import raise_if_cancelled
from evidentia.config import Settings
from evidentia.models.schemas import DateProvenance, SearchResult, SourceDocument
from evidentia.retrieval.base import (
    BaseSearchConnector,
    classify_authority_tier,
    extract_domain,
    extract_site_key,
    is_safe_http_url,
)
from evidentia.retrieval.extractor import (
    MAX_PAGE_CHARS,
    fetch_and_extract_page,
    select_preferred_date,
)
from evidentia.retrieval.specialist import ArxivConnector, HackerNewsConnector, WikipediaConnector
from evidentia.retrieval.web_search import DuckDuckGoConnector, TavilyConnector
from evidentia.security import redact_secrets, sanitize_untrusted_text
from evidentia.storage.cache import ResearchCache, canonicalize_url

# Minimum character length required for claim extraction (`claim_extractor.py` drops < 40 chars).
MIN_USABLE_TEXT_CHARS = 40
# Hard bounds for hydration concurrency and candidate backfill attempts per call.
HYDRATION_MAX_CONCURRENCY = 4
HYDRATION_MAX_ATTEMPTS_MULTIPLIER = 2
HYDRATION_MIN_EXTRA_ATTEMPTS = 4
HYDRATION_MAX_ATTEMPTS_CEILING = 30


def _resolve_max_attempts(max_sources: int, candidate_count: int, max_attempts: int | None) -> int:
    """Compute a bounded candidate attempt cap without allowing uncontrolled crawling."""
    if max_sources <= 0 or candidate_count <= 0:
        return 0
    if max_attempts is not None:
        if int(max_attempts) <= 0:
            return 0
        bounded = min(int(max_attempts), HYDRATION_MAX_ATTEMPTS_CEILING)
        return min(candidate_count, bounded)
    default_budget = min(
        HYDRATION_MAX_ATTEMPTS_CEILING,
        max(
            max_sources * HYDRATION_MAX_ATTEMPTS_MULTIPLIER,
            max_sources + HYDRATION_MIN_EXTRA_ATTEMPTS,
        ),
    )
    return min(candidate_count, default_budget)


def _evidence_tier(doc: SourceDocument) -> int | None:
    """Classify a hydrated candidate's usability tier (lower is stronger; None = unusable).

    - `0`: Full page text retrieved (`>= MIN_USABLE_TEXT_CHARS`)
    - `1`: Article intro extract fallback (`>= MIN_USABLE_TEXT_CHARS`)
    - `2`: Search snippet fallback (`>= MIN_USABLE_TEXT_CHARS`)
    - `None`: Empty or too thin to support claim extraction
    """
    if len((doc.full_text or "").strip()) >= MIN_USABLE_TEXT_CHARS:
        return 0
    if len((doc.excerpt or "").strip()) >= MIN_USABLE_TEXT_CHARS:
        if doc.excerpt_kind == "intro_extract" or doc.content_kind == "intro_extract":
            return 1
        return 2
    return None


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
    per_site: dict[str, int] = {}
    for hit in interleaved:
        if not is_safe_http_url(hit.url):
            continue
        site_key = extract_site_key(hit.url)
        if per_site.get(site_key, 0) < max_per_domain:
            primary.append(hit)
            per_site[site_key] = per_site.get(site_key, 0) + 1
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
        raise_if_cancelled()
        start = time.perf_counter()
        connector = self.connectors.get(provider)
        if connector is None:
            return SearchExecutionResult(provider, query, [], False, 0, error=f"Unknown provider: {provider}")

        if use_cache:
            cached = await asyncio.to_thread(self.cache.get_search, provider, query, max_results)
            raise_if_cancelled()
            if cached is not None:
                elapsed = int((time.perf_counter() - start) * 1000)
                return SearchExecutionResult(provider, query, cached, True, elapsed)

        try:
            raise_if_cancelled()
            results = await connector.search(query, max_results=max_results)
            raise_if_cancelled()
            if use_cache and results:
                await asyncio.to_thread(self.cache.set_search, provider, query, max_results, results)
            elapsed = int((time.perf_counter() - start) * 1000)
            return SearchExecutionResult(provider, query, results, False, elapsed)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            elapsed = int((time.perf_counter() - start) * 1000)
            # Automatic web fallback: if Tavily fails, gracefully try DuckDuckGo!
            if provider == "tavily" and "duckduckgo" in self.connectors:
                raise_if_cancelled()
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
        max_attempts: int | None = None,
        concurrency: int = HYDRATION_MAX_CONCURRENCY,
    ) -> tuple[list[SourceDocument], int]:
        """Deduplicate URLs, hydrate with bounded concurrency/backfill, and assign deterministic IDs.

        Failed, empty, or too-thin candidates (`< MIN_USABLE_TEXT_CHARS`) are replaced by later
        ranked candidates within a bounded attempt budget. Full-text sources take priority over
        failed-fetch excerpt fallbacks, while final selected sources always preserve original
        ranked order with contiguous `S#` identifiers.
        """
        if max_sources <= 0:
            return [], 0
        raise_if_cancelled()

        seen = set(existing_urls or set())
        ranked_candidates: list[SearchResult] = []
        for hit in search_results:
            if not is_safe_http_url(hit.url):
                continue
            canon = canonicalize_url(hit.url)
            if canon in seen:
                continue
            seen.add(canon)
            ranked_candidates.append(hit)

        attempt_limit = _resolve_max_attempts(max_sources, len(ranked_candidates), max_attempts)
        if attempt_limit <= 0:
            return [], 0

        effective_concurrency = max(1, min(int(concurrency), HYDRATION_MAX_CONCURRENCY))
        sem = asyncio.Semaphore(effective_concurrency)

        async def _hydrate_candidate(rank_idx: int, hit: SearchResult) -> tuple[int, SourceDocument]:
            raise_if_cancelled()
            async with sem:
                raise_if_cancelled()
                domain = extract_domain(hit.url)
                tier = classify_authority_tier(hit.url, hit.provider)
                # Community discovery channels (e.g. Hacker News) linking to an external article
                # must NEVER supply HN submission titles, posting dates, or discussion text as the
                # linked article's metadata/evidence; article metadata comes only from the article.
                is_community_linked_external = (
                    (hit.provider or "").strip().lower() == "hackernews"
                    and extract_site_key(hit.url) != "ycombinator.com"
                )
                neutral_title = f"Linked article ({domain})"
                resolved_title = neutral_title if is_community_linked_external else hit.title
                from_cache = False
                full_text = ""
                date_candidates: list[tuple[str | None, DateProvenance | None]] = (
                    []
                    if is_community_linked_external
                    else [(hit.published_date, hit.date_provenance)]
                )

                if use_cache:
                    try:
                        cached_page = await asyncio.to_thread(self.cache.get_page, hit.url)
                    except Exception:
                        cached_page = None
                    if cached_page is not None:
                        cached_text = (cached_page.get("cleaned_text") or "").strip()
                        if len(cached_text) >= MIN_USABLE_TEXT_CHARS:
                            full_text = cached_text
                            if is_community_linked_external:
                                cached_title = (cached_page.get("title") or "").strip()
                                if cached_title and "://" not in cached_title:
                                    resolved_title = cached_title
                            date_candidates.append(
                                (cached_page.get("published_date"), cached_page.get("date_provenance"))
                            )
                            from_cache = True

                if is_community_linked_external:
                    snippet_text = ""
                    raw_content = ""
                else:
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
                        try:
                            raise_if_cancelled()
                            page = await fetch_and_extract_page(hit.url, timeout=self.http_timeout)
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            page = None
                        raise_if_cancelled()
                        if page is not None:
                            if page.title and (
                                is_community_linked_external
                                or not (resolved_title or "").strip()
                                or (resolved_title or "").strip() == hit.url.strip()
                            ):
                                resolved_title = page.title
                            date_candidates.append((page.published_date, page.date_provenance))
                            page_text = (page.text or "").strip()
                            if len(page_text) >= MIN_USABLE_TEXT_CHARS and len(page_text) > len(snippet_text):
                                full_text = page_text
                                cacheable = True

                    resolved_date = select_preferred_date(date_candidates)
                    raise_if_cancelled()
                    if use_cache and cacheable and full_text:
                        try:
                            await asyncio.to_thread(
                                self.cache.set_page,
                                url=hit.url,
                                title=resolved_title,
                                domain=domain,
                                authority_tier=tier,
                                cleaned_text=full_text,
                                published_date=resolved_date.date,
                                date_provenance=resolved_date.provenance,
                            )
                        except Exception:
                            # Keep the fetched evidence even if a transient cache write fails.
                            pass
                else:
                    resolved_date = select_preferred_date(date_candidates)

                published_date = resolved_date.date
                date_provenance = resolved_date.provenance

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

                doc = SourceDocument(
                    source_id=f"S{start_index + rank_idx}",
                    url=hit.url,
                    title=resolved_title,
                    domain=domain,
                    provider=hit.provider,
                    authority_tier=tier,
                    published_date=published_date,
                    date_provenance=date_provenance,
                    excerpt=excerpt,
                    full_text=full_text[:MAX_PAGE_CHARS],
                    from_cache=from_cache,
                    word_count=len((full_text or excerpt).split()),
                    content_kind=doc_content_kind,
                    excerpt_kind=excerpt_kind,
                )
                return rank_idx, doc

        # Hydrate in bounded waves until `max_sources` primary full-text sources are collected
        # or `attempt_limit` ranked candidates have been tried.
        primary_docs: list[tuple[int, SourceDocument]] = []
        intro_fallbacks: list[tuple[int, SourceDocument]] = []
        snippet_fallbacks: list[tuple[int, SourceDocument]] = []
        cursor = 0

        while cursor < attempt_limit and len(primary_docs) < max_sources:
            raise_if_cancelled()
            open_primary_slots = max_sources - len(primary_docs)
            remaining_attempts = attempt_limit - cursor
            wave_size = min(open_primary_slots, remaining_attempts)
            wave = ranked_candidates[cursor : cursor + wave_size]
            wave_results = await asyncio.gather(
                *[_hydrate_candidate(cursor + offset, hit) for offset, hit in enumerate(wave)]
            )
            cursor += wave_size

            for rank_idx, doc in wave_results:
                ev_tier = _evidence_tier(doc)
                if ev_tier == 0:
                    primary_docs.append((rank_idx, doc))
                elif ev_tier == 1:
                    intro_fallbacks.append((rank_idx, doc))
                elif ev_tier == 2:
                    snippet_fallbacks.append((rank_idx, doc))

        selected: list[tuple[int, SourceDocument]] = list(primary_docs[:max_sources])
        if len(selected) < max_sources:
            need = max_sources - len(selected)
            selected.extend(intro_fallbacks[:need])
        if len(selected) < max_sources:
            need = max_sources - len(selected)
            selected.extend(snippet_fallbacks[:need])

        # Restore deterministic candidate-rank ordering and assign contiguous `S#` IDs.
        selected.sort(key=lambda item: item[0])
        final_docs: list[SourceDocument] = []
        page_cache_hits = 0
        for offset, (_, doc) in enumerate(selected):
            if doc.from_cache:
                page_cache_hits += 1
            final_docs.append(doc.model_copy(update={"source_id": f"S{start_index + offset}"}))
        return final_docs, page_cache_hits
