"""Resilient Multi-Provider LLM Router with role routing, pacing, failover & JSON self-healing."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import json
import math
import random
import re
import threading
import time
from typing import Any, TypeVar
from pydantic import BaseModel, ValidationError

from evidentia.cancellation import raise_if_cancelled
from evidentia.config import Settings
from evidentia.llm.base import (
    BaseLLMProvider,
    LLMProviderError,
    LLMResponse,
    TaskRole,
    bind_active_provider_pacer,
    parse_structured_output,
    reset_active_provider_pacer,
)
from evidentia.llm.providers import GeminiProvider, OpenAICompatibleProvider

T = TypeVar("T", bound=BaseModel)

_THROTTLE_MAX_IDENTITIES = 256
_MAX_RETRY_AFTER_SECONDS = 86400.0
_RETRY_AFTER_TEXT_RE = re.compile(
    r"(?:retry(?:[\s_-]+after|[\s_-]+in)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b"
    r"|retry[\s_-]*after\s*[:=]\s*(\d+(?:\.\d+)?)(?:\s*(?:s|sec|secs|second|seconds))?\b)",
    flags=re.IGNORECASE,
)


class QuotaCooldownExceededError(RuntimeError):
    """Raised when an active retry-after cooldown exceeds the caller's max wait budget."""

    def __init__(self, quota_id: str, remaining_seconds: float, max_wait_seconds: float) -> None:
        super().__init__(
            f"Retry-After cooldown for {quota_id} ({remaining_seconds:.1f}s) exceeds "
            f"max retry wait ({max_wait_seconds:.1f}s)."
        )
        self.quota_id = quota_id
        self.remaining_seconds = remaining_seconds
        self.max_wait_seconds = max_wait_seconds


class ProviderQuotaThrottle:
    """Process-local cooperative pacer and retry-cooldown tracker per provider quota identity.

    Uses monotonic slot reservation under a fast `threading.Lock` so concurrent routers
    (multiple research runs + eval jobs, even across event loops) share pacing intervals and
    retry-after boundaries per quota identity without holding any lock across `await` points
    and without stalling unrelated quota identities.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._clock = clock or time.monotonic
        self._sleep = sleep or asyncio.sleep
        self._lock = threading.Lock()
        self._next_allowed_at: dict[str, float] = {}
        self._cooldown_until: dict[str, float] = {}

    def _evict_expired_locked(self, now: float) -> None:
        if len(self._next_allowed_at) <= _THROTTLE_MAX_IDENTITIES and len(self._cooldown_until) <= _THROTTLE_MAX_IDENTITIES:
            return
        for store in (self._next_allowed_at, self._cooldown_until):
            stale = [k for k, ts in store.items() if ts <= now]
            for k in stale:
                store.pop(k, None)

    async def acquire(
        self,
        quota_id: str,
        min_interval_seconds: float,
        *,
        max_cooldown_wait_seconds: float | None = None,
    ) -> float:
        """Wait until `quota_id` passes both shared pacing and retry-cooldown boundaries."""
        interval = max(0.0, float(min_interval_seconds))
        total_waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                self._evict_expired_locked(now)
                cooldown = self._cooldown_until.get(quota_id, 0.0)
                if (
                    max_cooldown_wait_seconds is not None
                    and cooldown - now > max_cooldown_wait_seconds
                ):
                    raise QuotaCooldownExceededError(
                        quota_id, cooldown - now, max_cooldown_wait_seconds
                    )
                next_slot = self._next_allowed_at.get(quota_id, 0.0)
                gate = max(cooldown, next_slot)
                if now >= gate:
                    if interval > 0:
                        self._next_allowed_at[quota_id] = now + interval
                    return total_waited
                wait = gate - now
            await self._sleep(wait)
            total_waited += wait

    def remaining_cooldown(self, quota_id: str) -> float:
        """Return remaining active retry-cooldown seconds for `quota_id`, or 0.0."""
        with self._lock:
            now = self._clock()
            self._evict_expired_locked(now)
            cooldown = self._cooldown_until.get(quota_id, 0.0)
            return max(0.0, cooldown - now)

    def record_retry_backoff(self, quota_id: str, delay_seconds: float) -> None:
        """Push the shared retry cooldown boundary forward for `quota_id`."""
        delay = max(0.0, float(delay_seconds))
        if delay <= 0:
            return
        with self._lock:
            now = self._clock()
            self._evict_expired_locked(now)
            until = now + delay
            if until > self._cooldown_until.get(quota_id, 0.0):
                self._cooldown_until[quota_id] = until
            if until > self._next_allowed_at.get(quota_id, 0.0):
                self._next_allowed_at[quota_id] = until

    def reset(self) -> None:
        """Clear all tracked pacing and cooldown deadlines (primarily for tests)."""
        with self._lock:
            self._next_allowed_at.clear()
            self._cooldown_until.clear()


_SHARED_PROVIDER_THROTTLE = ProviderQuotaThrottle()


def get_shared_provider_throttle() -> ProviderQuotaThrottle:
    """Return the process-local shared `ProviderQuotaThrottle` instance."""
    return _SHARED_PROVIDER_THROTTLE


def reset_shared_provider_throttle() -> None:
    """Reset process-local shared pacing & cooldown state (primarily for tests)."""
    _SHARED_PROVIDER_THROTTLE.reset()


class RouterUsageStats:
    """Thread-safe per-run usage accounting isolated from shared provider throttle state."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.call_count: int = 0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.providers_used: set[str] = set()

    def record(self, input_tokens: int, output_tokens: int, provider_label: str) -> None:
        with self._lock:
            self.call_count += 1
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.providers_used.add(provider_label)

    def reset(self) -> None:
        with self._lock:
            self.call_count = 0
            self.total_input_tokens = 0
            self.total_output_tokens = 0
            self.providers_used.clear()


def provider_quota_identity(provider: BaseLLMProvider) -> str:
    """Resolve the process-local quota bucket key for `provider`."""
    qid = getattr(provider, "quota_identity", None)
    if isinstance(qid, str) and qid.strip():
        return qid.strip()
    return f"{provider.name.strip().lower()}:{provider.model.strip().lower()}"


def _normalize_response_tokens(raw: Any, provider_name: str, field_name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise LLMProviderError(
            provider_name,
            f"Provider returned malformed {field_name} usage metric.",
            retryable=False,
        )
    return max(0, raw)


def _validate_router_response(provider_name: str, resp: Any) -> tuple[LLMResponse, int, int, str]:
    if not isinstance(resp, LLMResponse) or not isinstance(resp.text, str):
        raise LLMProviderError(
            provider_name,
            "Provider returned an invalid response object.",
            retryable=False,
        )
    if not resp.text.strip():
        raise LLMProviderError(
            provider_name,
            "Provider returned empty completion text.",
            retryable=True,
        )
    if not isinstance(resp.provider, str) or not resp.provider.strip():
        raise LLMProviderError(
            provider_name,
            "Provider returned a malformed provider identifier.",
            retryable=False,
        )
    if not isinstance(resp.model, str) or not resp.model.strip():
        raise LLMProviderError(
            provider_name,
            "Provider returned a malformed model identifier.",
            retryable=False,
        )
    input_tokens = _normalize_response_tokens(resp.input_tokens, provider_name, "input_tokens")
    output_tokens = _normalize_response_tokens(resp.output_tokens, provider_name, "output_tokens")
    provider_label = f"{resp.provider}:{resp.model}"
    return resp, input_tokens, output_tokens, provider_label


class LLMRouter:
    """Routes requests across free-tier LLM providers with automatic fallback and schema retries.

    Key AI Engineering patterns implemented here:
    1. Role-based routing (fast extractor vs. deep long-context reasoner).
    2. Cooperative rate-limit pacing (prevents free-tier 429 bursts).
    3. Automatic provider failover (e.g., Groq -> Gemini -> OpenRouter).
    4. Structured-output validation loop (feeds Pydantic error back to the LLM to self-correct).
    """

    def __init__(
        self,
        fast_providers: list[BaseLLMProvider] | None = None,
        deep_providers: list[BaseLLMProvider] | None = None,
        min_interval_seconds: float = 0.5,
        max_retries_per_provider: int = 3,
        retry_base_delay: float = 1.2,
        max_retry_wait_seconds: float = 10.0,
        *,
        throttle: ProviderQuotaThrottle | None = None,
        _parent_stats: RouterUsageStats | None = None,
    ) -> None:
        self.fast_providers = fast_providers or []
        self.deep_providers = deep_providers or []
        self.min_interval_seconds = min_interval_seconds
        self.max_retries_per_provider = max(1, max_retries_per_provider)
        self.retry_base_delay = max(0.0, retry_base_delay)
        self.max_retry_wait_seconds = max(0.0, float(max_retry_wait_seconds))
        self._throttle = throttle if throttle is not None else get_shared_provider_throttle()
        self._stats = RouterUsageStats()
        self._parent_stats = _parent_stats

    @property
    def call_count(self) -> int:
        return self._stats.call_count

    @call_count.setter
    def call_count(self, value: int) -> None:
        with self._stats._lock:
            self._stats.call_count = value

    @property
    def total_input_tokens(self) -> int:
        return self._stats.total_input_tokens

    @total_input_tokens.setter
    def total_input_tokens(self, value: int) -> None:
        with self._stats._lock:
            self._stats.total_input_tokens = value

    @property
    def total_output_tokens(self) -> int:
        return self._stats.total_output_tokens

    @total_output_tokens.setter
    def total_output_tokens(self, value: int) -> None:
        with self._stats._lock:
            self._stats.total_output_tokens = value

    @property
    def providers_used(self) -> set[str]:
        return self._stats.providers_used

    @providers_used.setter
    def providers_used(self, value: set[str]) -> None:
        with self._stats._lock:
            self._stats.providers_used = value

    def scoped(self) -> "LLMRouter":
        """Create a per-run router view with isolated usage counters sharing the same throttle."""
        return LLMRouter(
            fast_providers=list(self.fast_providers),
            deep_providers=list(self.deep_providers),
            min_interval_seconds=self.min_interval_seconds,
            max_retries_per_provider=self.max_retries_per_provider,
            retry_base_delay=self.retry_base_delay,
            max_retry_wait_seconds=self.max_retry_wait_seconds,
            throttle=self._throttle,
            _parent_stats=self._stats,
        )

    def _record_usage(self, input_tokens: int, output_tokens: int, provider_label: str) -> None:
        self._stats.record(input_tokens, output_tokens, provider_label)
        if self._parent_stats is not None:
            self._parent_stats.record(input_tokens, output_tokens, provider_label)

    @classmethod
    def from_settings(cls, settings: Settings) -> "LLMRouter":
        """Build a configured $0 provider pool from `.env` settings."""
        gemini_deep = (
            GeminiProvider(settings.gemini_api_key, settings.gemini_model, name="gemini-flash")
            if settings.gemini_api_key.strip()
            else None
        )
        gemini_fast = (
            GeminiProvider(settings.gemini_api_key, settings.gemini_fast_model, name="gemini-lite")
            if settings.gemini_api_key.strip() and settings.gemini_fast_model != settings.gemini_model
            else None
        )
        groq = (
            OpenAICompatibleProvider(
                name="groq",
                api_key=settings.groq_api_key,
                base_url="https://api.groq.com/openai/v1",
                model=settings.groq_model,
            )
            if settings.groq_api_key.strip()
            else None
        )
        openrouter = (
            OpenAICompatibleProvider(
                name="openrouter",
                api_key=settings.openrouter_api_key,
                base_url="https://openrouter.ai/api/v1",
                model=settings.openrouter_model,
                extra_headers={"HTTP-Referer": "https://github.com/evidentia-ai", "X-Title": "EVIDENTIA"},
            )
            if settings.openrouter_api_key.strip()
            else None
        )
        ollama = (
            OpenAICompatibleProvider(
                name="ollama",
                api_key="ollama",
                base_url=settings.ollama_base_url,
                model=settings.ollama_model,
            )
            if settings.ollama_base_url.strip()
            else None
        )

        # Fast extraction prefers Groq speed, then Gemini Lite, Gemini Deep, OpenRouter, Ollama
        fast_pool = [p for p in (groq, gemini_fast, gemini_deep, openrouter, ollama) if p is not None]
        # Deep reasoning prefers Gemini Deep, with automatic fallback to Gemini Fast, Groq, OpenRouter, Ollama
        deep_pool = [p for p in (gemini_deep, gemini_fast, groq, openrouter, ollama) if p is not None]

        return cls(fast_providers=fast_pool, deep_providers=deep_pool)

    def has_providers(self) -> bool:
        return bool(self.fast_providers or self.deep_providers)

    def reset_stats(self) -> None:
        self._stats.reset()

    def _pool_for(
        self,
        role: TaskRole,
        *,
        prefer_different_from: set[str] | None = None,
    ) -> list[BaseLLMProvider]:
        pool = list(self.fast_providers if role == TaskRole.FAST_EXTRACT else self.deep_providers)
        if not pool:
            pool = list(self.deep_providers or self.fast_providers)
        if not pool:
            raise LLMProviderError(
                "router",
                "No LLM API keys configured! Copy `.env.example` to `.env` and add a free "
                "GEMINI_API_KEY (https://aistudio.google.com/apikey) or GROQ_API_KEY.",
                retryable=False,
            )
        if prefer_different_from:
            preferred = [
                p for p in pool if f"{p.name}:{p.model}" not in prefer_different_from and p.name not in prefer_different_from
            ]
            fallback = [p for p in pool if p not in preferred]
            if preferred:
                return preferred + fallback
        return pool

    def _extract_text_retry_after(self, error_message: str) -> float | None:
        hint_match = _RETRY_AFTER_TEXT_RE.search(error_message)
        if not hint_match:
            return None
        token = hint_match.group(1) or hint_match.group(2)
        if token is None:
            return None
        try:
            value = float(token)
        except ValueError:
            return None
        if not math.isfinite(value) or value < 0:
            return None
        return min(_MAX_RETRY_AFTER_SECONDS, value)

    def _compute_retry_delay(self, attempt: int, error_message: str) -> float:
        if self.retry_base_delay <= 0:
            return 0.0
        backoff = self.retry_base_delay * (2 ** attempt)
        return min(self.max_retry_wait_seconds, backoff + random.uniform(0.0, 0.35))

    async def _pace(self, provider: BaseLLMProvider) -> float:
        quota_id = provider_quota_identity(provider)
        return await self._throttle.acquire(
            quota_id,
            self.min_interval_seconds,
            max_cooldown_wait_seconds=self.max_retry_wait_seconds,
        )

    async def generate_text(
        self,
        *,
        role: TaskRole,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.2,
        prefer_different_from: set[str] | None = None,
    ) -> LLMResponse:
        """Execute a call with shared provider pacing/cooldown + automatic failover."""
        raise_if_cancelled()
        pool = self._pool_for(role, prefer_different_from=prefer_different_from)
        errors: list[str] = []

        for provider in pool:
            raise_if_cancelled()
            quota_id = provider_quota_identity(provider)
            for attempt in range(self.max_retries_per_provider):
                raise_if_cancelled()
                try:
                    await self._pace(provider)
                except QuotaCooldownExceededError as cooldown_exc:
                    errors.append(f"[{provider.name}] {cooldown_exc}")
                    break
                raise_if_cancelled()

                pacer_token = bind_active_provider_pacer(lambda _p=provider: self._pace(_p))
                try:
                    raw_resp = await provider.generate(
                        system_prompt,
                        user_prompt,
                        json_mode=json_mode,
                        temperature=temperature,
                    )
                    raise_if_cancelled()
                    resp, input_tokens, output_tokens, provider_label = _validate_router_response(
                        provider.name, raw_resp
                    )
                    self._record_usage(input_tokens, output_tokens, provider_label)
                    return resp
                except QuotaCooldownExceededError as cooldown_exc:
                    errors.append(f"[{provider.name}] {cooldown_exc}")
                    break
                except LLMProviderError as exc:
                    errors.append(str(exc))
                    if exc.retryable:
                        explicit_retry_after = exc.retry_after_seconds
                        if explicit_retry_after is None:
                            explicit_retry_after = self._extract_text_retry_after(str(exc))
                        if explicit_retry_after is not None:
                            if explicit_retry_after > 0:
                                self._throttle.record_retry_backoff(quota_id, explicit_retry_after)
                            if explicit_retry_after > self.max_retry_wait_seconds:
                                break
                        else:
                            delay = self._compute_retry_delay(attempt, str(exc))
                            if delay > 0:
                                self._throttle.record_retry_backoff(quota_id, delay)
                    if not exc.retryable or attempt >= self.max_retries_per_provider - 1:
                        break
                finally:
                    reset_active_provider_pacer(pacer_token)

        raise LLMProviderError(
            "router",
            "All configured LLM providers failed:\n" + "\n".join(errors),
            retryable=False,
        )

    async def generate_structured(
        self,
        *,
        role: TaskRole,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        temperature: float = 0.15,
        max_validation_retries: int = 2,
        prefer_different_from: set[str] | None = None,
    ) -> tuple[T, LLMResponse]:
        """Generate and validate strict Pydantic structured output with automatic self-healing."""
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        enriched_system = (
            f"{system_prompt}\n\n"
            "CRITICAL OUTPUT CONTRACT:\n"
            "Respond with ONLY a valid JSON object matching this exact JSON Schema (no markdown commentary):\n"
            f"{schema_json}"
        )

        current_prompt = user_prompt
        last_error: Exception | None = None

        for attempt in range(max_validation_retries + 1):
            raise_if_cancelled()
            resp = await self.generate_text(
                role=role,
                system_prompt=enriched_system,
                user_prompt=current_prompt,
                json_mode=True,
                temperature=temperature,
                prefer_different_from=prefer_different_from,
            )
            try:
                parsed = parse_structured_output(resp.text, schema)
                return parsed, resp
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = exc
                if attempt >= max_validation_retries:
                    break
                current_prompt = (
                    f"{user_prompt}\n\n"
                    "Your previous JSON response failed schema validation with this error:\n"
                    f"{exc}\n\n"
                    "Return ONLY a corrected JSON object that strictly satisfies the schema."
                )

        raise LLMProviderError(
            "router",
            f"Structured output validation failed after retries for {schema.__name__}: {last_error}",
            retryable=False,
        )
