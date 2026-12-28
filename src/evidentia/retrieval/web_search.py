"""Zero-cost Web Search connectors: Tavily (1,000/mo free, no card) + DuckDuckGo (keyless)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import math
import threading
import httpx

from evidentia.cancellation import current_cancel_event, raise_if_cancelled
from evidentia.models.schemas import DateProvenance, SearchResult
from evidentia.retrieval.base import BaseSearchConnector
from evidentia.retrieval.extractor import normalize_date

DDGS_MAX_CONCURRENCY = 4
_DDGS_EXECUTOR_LOCK = threading.Lock()
_DDGS_EXECUTOR: ThreadPoolExecutor | None = None


def _get_ddgs_executor() -> ThreadPoolExecutor:
    global _DDGS_EXECUTOR
    with _DDGS_EXECUTOR_LOCK:
        if _DDGS_EXECUTOR is None:
            _DDGS_EXECUTOR = ThreadPoolExecutor(
                max_workers=DDGS_MAX_CONCURRENCY,
                thread_name_prefix="evidentia-ddgs",
            )
        return _DDGS_EXECUTOR


class TavilyConnector(BaseSearchConnector):
    """Calls Tavily's REST API directly via httpx (1,000 free AI searches/month, no credit card)."""

    name = "tavily"

    def __init__(self, api_key: str, timeout: float = 15.0) -> None:
        self.api_key = api_key
        self.timeout = timeout

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        raise_if_cancelled()
        if not self.api_key.strip():
            return []

        payload = {
            "api_key": self.api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_raw_content": False,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post("https://api.tavily.com/search", json=payload)
            resp.raise_for_status()
            data = resp.json()

        results: list[SearchResult] = []
        for item in data.get("results", []):
            url = item.get("url")
            if not url:
                continue
            published = normalize_date(item.get("published_date"))
            date_provenance: DateProvenance = "published" if published else "unknown"
            results.append(
                SearchResult(
                    title=item.get("title") or url,
                    url=url,
                    snippet=item.get("content") or "",
                    provider=self.name,
                    published_date=published,
                    date_provenance=date_provenance,
                    score=float(item.get("score") or 0.0),
                    raw_content=item.get("raw_content"),
                )
            )
        return results


class DuckDuckGoConnector(BaseSearchConnector):
    """Keyless, $0 web search via `ddgs` (great fallback when Tavily is unconfigured or capped)."""

    name = "duckduckgo"

    def __init__(self, timeout: float = 15.0) -> None:
        self.timeout = timeout

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        cancel_event = current_cancel_event()
        raise_if_cancelled(cancel_event)
        ddgs_timeout = max(1, int(math.ceil(max(0.1, float(self.timeout)))))

        def _run_ddg() -> list[dict]:
            if cancel_event is not None and cancel_event.is_set():
                return []
            from ddgs import DDGS

            with DDGS(timeout=ddgs_timeout) as ddgs:
                if cancel_event is not None and cancel_event.is_set():
                    return []
                return list(ddgs.text(query, max_results=max_results))

        loop = asyncio.get_running_loop()
        raw_items = await asyncio.wait_for(
            loop.run_in_executor(_get_ddgs_executor(), _run_ddg),
            timeout=self.timeout,
        )
        raise_if_cancelled(cancel_event)
        results: list[SearchResult] = []
        for item in raw_items:
            url = item.get("href") or item.get("url")
            if not url:
                continue
            results.append(
                SearchResult(
                    title=item.get("title") or url,
                    url=url,
                    snippet=item.get("body") or item.get("snippet") or "",
                    provider=self.name,
                    score=0.5,
                )
            )
        return results
