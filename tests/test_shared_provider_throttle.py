"""Offline regression tests for shared provider throttle, per-run accounting, and direct eval bounds (M2-08)."""

from __future__ import annotations

import asyncio
import heapq
import json
from pathlib import Path
import pytest

from evidentia.config import Settings
from evidentia.engine.pipeline import ResearchPipeline
from evidentia.evals.runner import run_eval_suite
from evidentia.llm.base import BaseLLMProvider, LLMProviderError, LLMResponse, TaskRole
from evidentia.llm.providers import GeminiProvider, OpenAICompatibleProvider
from evidentia.llm.router import (
    LLMRouter,
    ProviderQuotaThrottle,
    provider_quota_identity,
)
from evidentia.models.schemas import SearchResult
from evidentia.retrieval.base import BaseSearchConnector
from evidentia.retrieval.manager import RetrievalManager
from evidentia.storage.cache import ResearchCache
from evidentia.storage.database import Database
from evidentia.storage.trace_store import TraceStore


class _FakeAsyncClock:
    """Deterministic virtual clock driving `ProviderQuotaThrottle` without wall-clock sleeps."""

    def __init__(self, start: float = 0.0) -> None:
        self.t = start
        self._seq = 0
        self._waiters: list[tuple[float, int, asyncio.Future[None]]] = []

    def now(self) -> float:
        return self.t

    async def sleep(self, delay: float) -> None:
        if delay <= 0:
            await asyncio.sleep(0)
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._seq += 1
        heapq.heappush(self._waiters, (self.t + delay, self._seq, fut))
        await fut

    def step_next(self) -> bool:
        while self._waiters:
            due, _, fut = heapq.heappop(self._waiters)
            if fut.cancelled():
                continue
            self.t = max(self.t, due)
            if not fut.done():
                fut.set_result(None)
            return True
        return False

    async def drain(self, tasks: list[asyncio.Task]) -> None:
        while not all(t.done() for t in tasks):
            # Yield enough turns for ready coroutines to either finish or register new sleepers
            for _ in range(5):
                await asyncio.sleep(0)
                if all(t.done() for t in tasks):
                    return
            if not self.step_next():
                await asyncio.sleep(0)


class _QuotaMockProvider(BaseLLMProvider):
    def __init__(
        self,
        *,
        name: str,
        model: str,
        quota_id: str,
        clock: _FakeAsyncClock,
        log: list[tuple[str, str, float]],
        job_label: str,
        fail_once_with: LLMProviderError | None = None,
    ) -> None:
        self.name = name
        self.model = model
        self._quota_id = quota_id
        self._clock = clock
        self._log = log
        self._job_label = job_label
        self._fail_once = fail_once_with
        self._failed = False

    @property
    def quota_identity(self) -> str:
        return self._quota_id

    async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2) -> LLMResponse:
        self._log.append((self._job_label, self._quota_id, round(self._clock.now(), 4)))
        if self._fail_once is not None and not self._failed:
            self._failed = True
            raise self._fail_once
        return LLMResponse(text="ok", provider=self.name, model=self.model, input_tokens=10, output_tokens=5)


async def test_fake_clock_two_research_jobs_and_eval_share_pacing_and_retry_boundaries() -> None:
    clock = _FakeAsyncClock(start=10.0)
    shared_throttle = ProviderQuotaThrottle(clock=clock.now, sleep=clock.sleep)
    dispatches: list[tuple[str, str, float]] = []

    shared_qid = "groq:acct-1:llama-3.3"

    # Separate routers (two concurrent research jobs + one eval job) sharing one process-local throttle
    r_job1 = LLMRouter(
        fast_providers=[
            _QuotaMockProvider(
                name="groq",
                model="llama-3.3",
                quota_id=shared_qid,
                clock=clock,
                log=dispatches,
                job_label="research_1",
            )
        ],
        min_interval_seconds=0.5,
        retry_base_delay=1.2,
        throttle=shared_throttle,
    )
    r_job2 = LLMRouter(
        fast_providers=[
            _QuotaMockProvider(
                name="groq",
                model="llama-3.3",
                quota_id=shared_qid,
                clock=clock,
                log=dispatches,
                job_label="research_2",
            )
        ],
        min_interval_seconds=0.5,
        retry_base_delay=1.2,
        throttle=shared_throttle,
    )
    r_eval = LLMRouter(
        fast_providers=[
            _QuotaMockProvider(
                name="groq",
                model="llama-3.3",
                quota_id=shared_qid,
                clock=clock,
                log=dispatches,
                job_label="eval_job",
            )
        ],
        min_interval_seconds=0.5,
        retry_base_delay=1.2,
        throttle=shared_throttle,
    )

    # Part 1: Concurrent pacing across 2 research jobs + eval -> strictly >= 0.5s apart
    tasks = [
        asyncio.create_task(r_job1.generate_text(role=TaskRole.FAST_EXTRACT, system_prompt="s", user_prompt="u1")),
        asyncio.create_task(r_job2.generate_text(role=TaskRole.FAST_EXTRACT, system_prompt="s", user_prompt="u2")),
        asyncio.create_task(r_eval.generate_text(role=TaskRole.FAST_EXTRACT, system_prompt="s", user_prompt="u3")),
    ]
    await clock.drain(tasks)
    await asyncio.gather(*tasks)

    times_part1 = [ts for _, _, ts in dispatches]
    assert times_part1 == [10.0, 10.5, 11.0]

    # Part 2: Job 1 hits 429 "retry after 3s" -> Job 2 and Eval MUST share that 3s cooldown boundary!
    dispatches.clear()
    clock.t = 20.0
    r_retry_job1 = LLMRouter(
        fast_providers=[
            _QuotaMockProvider(
                name="groq",
                model="llama-3.3",
                quota_id=shared_qid,
                clock=clock,
                log=dispatches,
                job_label="research_1_retry",
                fail_once_with=LLMProviderError("groq", "429 Too Many Requests; retry after 3s", retryable=True),
            )
        ],
        min_interval_seconds=0.5,
        max_retries_per_provider=2,
        retry_base_delay=1.0,
        throttle=shared_throttle,
    )

    t1 = asyncio.create_task(
        r_retry_job1.generate_text(role=TaskRole.FAST_EXTRACT, system_prompt="s", user_prompt="u_429")
    )
    # Let job 1 fail with 429 at t=20.0 and record the 3.0s shared cooldown (until t=23.0)
    await asyncio.sleep(0)
    t2 = asyncio.create_task(
        r_job2.generate_text(role=TaskRole.FAST_EXTRACT, system_prompt="s", user_prompt="u_after_429_a")
    )
    t3 = asyncio.create_task(
        r_eval.generate_text(role=TaskRole.FAST_EXTRACT, system_prompt="s", user_prompt="u_after_429_b")
    )
    await clock.drain([t1, t2, t3])
    await asyncio.gather(t1, t2, t3)

    # First entry is Job 1's failed attempt at t=20.0; next 3 calls (Job 1 retry + Job 2 + Eval)
    # must ALL occur at >= 23.0 (never during the 3s cooldown) and spaced by 0.5s!
    assert dispatches[0] == ("research_1_retry", shared_qid, 20.0)
    after_cooldown_times = [ts for _, _, ts in dispatches[1:]]
    assert after_cooldown_times == [23.0, 23.5, 24.0]


async def test_unrelated_quota_identities_are_independent_and_hash_api_keys() -> None:
    secret_a = "AIzaSySecretAccountKeyA_9999"
    secret_b = "AIzaSySecretAccountKeyB_8888"
    g_a1 = GeminiProvider(secret_a, "gemini-3.5-flash-lite", name="gemini-lite")
    g_a2 = GeminiProvider(secret_a, "gemini-3.5-flash-lite", name="gemini-alias")
    g_b = GeminiProvider(secret_b, "gemini-3.5-flash-lite", name="gemini-lite")
    g_other_model = GeminiProvider(secret_a, "gemini-3.5-flash", name="gemini-flash")

    assert provider_quota_identity(g_a1) == provider_quota_identity(g_a2)
    assert provider_quota_identity(g_a1) != provider_quota_identity(g_b)
    assert provider_quota_identity(g_a1) != provider_quota_identity(g_other_model)
    assert secret_a not in provider_quota_identity(g_a1)
    assert secret_b not in provider_quota_identity(g_b)

    o1 = OpenAICompatibleProvider(
        name="groq", api_key="gsk_secret_1", base_url="https://api.groq.com/openai/v1/", model="llama-3.3"
    )
    o2 = OpenAICompatibleProvider(
        name="groq", api_key="gsk_secret_1", base_url="HTTPS://API.GROQ.COM/openai/v1", model="llama-3.3"
    )
    o_diff_key = OpenAICompatibleProvider(
        name="groq", api_key="gsk_secret_2", base_url="https://api.groq.com/openai/v1", model="llama-3.3"
    )
    assert provider_quota_identity(o1) == provider_quota_identity(o2)
    assert provider_quota_identity(o1) != provider_quota_identity(o_diff_key)
    assert "gsk_secret_1" not in provider_quota_identity(o1)

    # Active cooldown on quota A must NOT stall unrelated quota B
    clock = _FakeAsyncClock(start=50.0)
    throttle = ProviderQuotaThrottle(clock=clock.now, sleep=clock.sleep)
    dispatches: list[tuple[str, str, float]] = []

    throttle.record_retry_backoff("groq:acct-a:llama", 5.0)
    router_a = LLMRouter(
        fast_providers=[
            _QuotaMockProvider(
                name="groq", model="llama", quota_id="groq:acct-a:llama", clock=clock, log=dispatches, job_label="A"
            )
        ],
        min_interval_seconds=0.5,
        throttle=throttle,
    )
    router_b = LLMRouter(
        fast_providers=[
            _QuotaMockProvider(
                name="gemini", model="flash", quota_id="gemini:acct-b:flash", clock=clock, log=dispatches, job_label="B"
            )
        ],
        min_interval_seconds=0.5,
        throttle=throttle,
    )

    ta = asyncio.create_task(router_a.generate_text(role=TaskRole.FAST_EXTRACT, system_prompt="s", user_prompt="a"))
    tb = asyncio.create_task(router_b.generate_text(role=TaskRole.FAST_EXTRACT, system_prompt="s", user_prompt="b"))
    await clock.drain([ta, tb])
    await asyncio.gather(ta, tb)

    by_job = {job: ts for job, _, ts in dispatches}
    assert by_job["B"] == 50.0  # Ran immediately with zero delay
    assert by_job["A"] == 55.0  # Waited full 5.0s cooldown


async def test_cancellation_while_waiting_on_throttle_leaves_other_callers_unblocked() -> None:
    clock = _FakeAsyncClock(start=0.0)
    throttle = ProviderQuotaThrottle(clock=clock.now, sleep=clock.sleep)

    # First acquire at t=0.0 pushes next slot to t=2.0
    assert await throttle.acquire("shared:q", 2.0) == 0.0

    waiting = asyncio.create_task(throttle.acquire("shared:q", 2.0))
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting

    # Subsequent caller acquires cleanly at t=2.0 (slot was not lost by the cancelled waiter)
    next_task = asyncio.create_task(throttle.acquire("shared:q", 2.0))
    await clock.drain([next_task])
    waited = await next_task
    assert waited == 2.0
    assert clock.now() == 2.0


async def test_concurrent_pipeline_runs_isolate_usage_counters_without_mixing(tmp_path: Path) -> None:
    db = Database(tmp_path / "isolated_runs.db")
    settings = Settings(_env_file=None, evidentia_db_path=str(tmp_path / "isolated_runs.db"))

    class _TopicTaggedLLM(BaseLLMProvider):
        name = "tagged-mock"
        model = "v1"

        def __init__(self) -> None:
            self.calls_by_tag: dict[str, int] = {"alpha": 0, "beta": 0}

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2) -> LLMResponse:
            tag = "alpha" if "Alpha Topic" in user_prompt else "beta"
            self.calls_by_tag[tag] += 1
            # Interleave async execution of both concurrent runs
            await asyncio.sleep(0.01 if tag == "alpha" else 0.005)
            in_tok, out_tok = (111, 22) if tag == "alpha" else (333, 44)
            prov, mod = ("prov-alpha", "m-alpha") if tag == "alpha" else ("prov-beta", "m-beta")

            if "target_clusters" in system_prompt:
                payload = {
                    "topic_summary": f"Summary of {tag}",
                    "target_clusters": ["Core"],
                    "queries": [
                        {
                            "query": f"{tag} research query",
                            "angle": "core",
                            "connectors": ["web"],
                        }
                    ],
                }
            elif "verbatim_quote" in system_prompt:
                payload = {
                    "claims": [
                        {
                            "statement": f"{tag} cells achieved 400 Wh/kg in laboratory prototypes.",
                            "verbatim_quote": f"{tag} cells achieved 400 Wh/kg in controlled laboratory prototypes.",
                            "topic_cluster": "Core",
                            "confidence": 0.9,
                        }
                    ]
                }
            elif "edges" in system_prompt and "conflicts" in system_prompt:
                payload = {"edges": [], "conflicts": []}
            else:
                payload = {
                    "executive_summary": f"Summary for {tag} [S1].",
                    "sections": [
                        {
                            "heading": "Findings",
                            "content_markdown": f"Verified {tag} finding [S1].",
                            "source_ids": ["S1"],
                            "claim_ids": ["S1_C1"],
                        }
                    ],
                }
            return LLMResponse(
                text=json.dumps(payload),
                provider=prov,
                model=mod,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )

    class _TopicSearch(BaseSearchConnector):
        name = "duckduckgo"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            tag = "alpha" if "alpha" in query else "beta"
            return [
                SearchResult(
                    title=f"{tag} Source",
                    url=f"https://{tag}.example.org/study",
                    snippet=f"{tag} summary.",
                    provider=self.name,
                    raw_content=f"{tag} cells achieved 400 Wh/kg in controlled laboratory prototypes. " * 6,
                )
            ]

    llm = _TopicTaggedLLM()
    shared_router = LLMRouter(
        fast_providers=[llm],
        deep_providers=[llm],
        min_interval_seconds=0.0,
        retry_base_delay=0.0,
    )
    pipeline = ResearchPipeline(
        settings=settings,
        router=shared_router,
        retrieval=RetrievalManager(cache=ResearchCache(db), connectors={"duckduckgo": _TopicSearch()}),
        trace_store=TraceStore(db),
    )

    report_a, report_b = await asyncio.gather(
        pipeline.run("Alpha Topic evaluation", depth="quick", use_cache=False, enable_skeptic=False),
        pipeline.run("Beta Topic evaluation", depth="quick", use_cache=False, enable_skeptic=False),
    )

    a_calls = llm.calls_by_tag["alpha"]
    b_calls = llm.calls_by_tag["beta"]
    assert a_calls >= 3 and b_calls >= 3

    # Each report's counters strictly reflect ONLY its own run — zero cross-run mixing or resets
    assert report_a.metrics.llm_calls == a_calls
    assert report_a.metrics.total_input_tokens == a_calls * 111
    assert report_a.metrics.total_output_tokens == a_calls * 22
    assert report_a.metrics.providers_used == ["prov-alpha:m-alpha"]

    assert report_b.metrics.llm_calls == b_calls
    assert report_b.metrics.total_input_tokens == b_calls * 333
    assert report_b.metrics.total_output_tokens == b_calls * 44
    assert report_b.metrics.providers_used == ["prov-beta:m-beta"]

    # Sequential run 3 starts fresh from 0 (does not inherit counts from runs 1 & 2)
    llm.calls_by_tag["alpha"] = 0
    report_c = await pipeline.run("Alpha Topic follow-up", depth="quick", use_cache=False, enable_skeptic=False)
    assert report_c.metrics.llm_calls == llm.calls_by_tag["alpha"]
    assert report_c.metrics.total_input_tokens == llm.calls_by_tag["alpha"] * 111


@pytest.mark.parametrize("bad_limit", [0, -1, -50, True, False, "2", 1.5])
async def test_direct_eval_runner_rejects_invalid_limit_before_any_provider_call(
    tmp_path: Path, bad_limit: object
) -> None:
    db = Database(tmp_path / "eval_guard.db")
    settings = Settings(_env_file=None, evidentia_db_path=str(tmp_path / "eval_guard.db"))
    provider_calls = 0
    search_calls = 0

    class _CountingLLM(BaseLLMProvider):
        name = "counting-llm"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2) -> LLMResponse:
            nonlocal provider_calls
            provider_calls += 1
            return LLMResponse(text="{}", provider=self.name, model=self.model)

    class _CountingSearch(BaseSearchConnector):
        name = "duckduckgo"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            nonlocal search_calls
            search_calls += 1
            return []

    router = LLMRouter(fast_providers=[_CountingLLM()], deep_providers=[_CountingLLM()], min_interval_seconds=0.0)
    store = TraceStore(db)
    pipeline = ResearchPipeline(
        settings=settings,
        router=router,
        retrieval=RetrievalManager(cache=ResearchCache(db), connectors={"duckduckgo": _CountingSearch()}),
        trace_store=store,
    )

    with pytest.raises(ValueError, match="Invalid eval limit"):
        await run_eval_suite(pipeline, limit=bad_limit)  # type: ignore[arg-type]

    assert provider_calls == 0
    assert search_calls == 0
    assert store.list_eval_runs() == []


async def test_direct_eval_runner_rejects_invalid_depth_before_any_provider_call(tmp_path: Path) -> None:
    db = Database(tmp_path / "eval_depth_guard.db")
    settings = Settings(_env_file=None, evidentia_db_path=str(tmp_path / "eval_depth_guard.db"))
    provider_calls = 0

    class _CountingLLM(BaseLLMProvider):
        name = "counting-llm"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2) -> LLMResponse:
            nonlocal provider_calls
            provider_calls += 1
            return LLMResponse(text="{}", provider=self.name, model=self.model)

    router = LLMRouter(fast_providers=[_CountingLLM()], deep_providers=[_CountingLLM()], min_interval_seconds=0.0)
    pipeline = ResearchPipeline(
        settings=settings,
        router=router,
        retrieval=RetrievalManager(cache=ResearchCache(db), connectors={}),
        trace_store=TraceStore(db),
    )

    with pytest.raises(ValueError, match="Invalid eval depth"):
        await run_eval_suite(pipeline, limit=1, depth="ultra")

    assert provider_calls == 0
