"""Concrete $0-cost LLM provider implementations (Gemini, Groq, OpenRouter, Ollama).

Teaching note:
Notice how Groq, OpenRouter, and Ollama ALL use the exact same `OpenAICompatibleProvider`
class because the industry converged on the OpenAI Chat Completions wire protocol!
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import ipaddress
import math
import re
import time
from typing import Any
from urllib.parse import urlparse

from evidentia.cancellation import current_cancel_event, raise_if_cancelled
from evidentia.llm.base import (
    BaseLLMProvider,
    LLMProviderError,
    LLMResponse,
    pace_active_provider_retry,
)
from evidentia.security import redact_secrets

_DEFAULT_SCHEME_PORTS = {"http": 80, "https": 443}
_MAX_RETRY_AFTER_SECONDS = 86400.0
_RETRY_AFTER_TEXT_RE = re.compile(
    r"(?:retry(?:[\s_-]+after|[\s_-]+in)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b"
    r"|retry[\s_-]*after\s*[:=]\s*(\d+(?:\.\d+)?)(?:\s*(?:s|sec|secs|second|seconds))?\b)",
    flags=re.IGNORECASE,
)


def _api_key_fingerprint(api_key: str) -> str:
    """Return a non-reversible short digest of an API key for quota-bucket keying (never raw keys)."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        return "anon"
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]


def _normalize_endpoint(base_url: str) -> str:
    raw = (base_url or "").strip()
    if not raw:
        return "default"
    try:
        parsed = urlparse(raw)
        scheme = (parsed.scheme or "https").lower()
        hostname = (parsed.hostname or "").lower()
        port = parsed.port
        path = (parsed.path or "").rstrip("/")
        if hostname:
            if ":" in hostname:
                try:
                    hostname = ipaddress.ip_address(hostname).compressed
                except ValueError:
                    pass
                host_part = f"[{hostname}]"
            else:
                host_part = hostname
            default_port = _DEFAULT_SCHEME_PORTS.get(scheme)
            if port is not None and port != default_port:
                authority = f"{host_part}:{port}"
            else:
                authority = host_part
            return f"{scheme}://{authority}{path}"
    except ValueError:
        pass
    return raw.rstrip("/").lower()


def _get_header_ci(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    target = name.lower()
    if hasattr(headers, "items"):
        try:
            for key, value in headers.items():
                if isinstance(key, str) and key.lower() == target and value is not None:
                    return str(value)
        except Exception:
            return None
    return None


def _parse_retry_after_value(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            return None
        return min(_MAX_RETRY_AFTER_SECONDS, max(0.0, val))
    text = str(raw).strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        seconds = None
    if seconds is not None:
        if not math.isfinite(seconds):
            return None
        return min(_MAX_RETRY_AFTER_SECONDS, max(0.0, seconds))
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = (dt - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(delta):
        return None
    return min(_MAX_RETRY_AFTER_SECONDS, max(0.0, delta))


def _extract_retry_after_seconds(exc: Exception, message: str) -> float | None:
    """Extract a structured Retry-After cooldown (seconds) from SDK response headers or text hints."""
    header_sources = (
        getattr(getattr(exc, "response", None), "headers", None),
        getattr(exc, "headers", None),
    )
    for headers in header_sources:
        raw_retry_after = _get_header_ci(headers, "retry-after")
        if raw_retry_after is not None:
            parsed = _parse_retry_after_value(raw_retry_after)
            if parsed is not None:
                return parsed
        raw_retry_after_ms = _get_header_ci(headers, "retry-after-ms")
        if raw_retry_after_ms is not None:
            try:
                ms_val = float(raw_retry_after_ms.strip())
            except ValueError:
                ms_val = float("nan")
            if math.isfinite(ms_val):
                return min(_MAX_RETRY_AFTER_SECONDS, max(0.0, ms_val / 1000.0))

    direct_attr = getattr(exc, "retry_after", None)
    if direct_attr is not None:
        parsed_attr = _parse_retry_after_value(direct_attr)
        if parsed_attr is not None:
            return parsed_attr

    match = _RETRY_AFTER_TEXT_RE.search(message or "")
    if match:
        token = match.group(1) or match.group(2)
        if token is not None:
            return _parse_retry_after_value(token)
    return None

_RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_NON_RETRYABLE_HTTP_STATUS = frozenset({400, 401, 403, 404, 422})
_RETRYABLE_EXC_NAMES = frozenset({
    "APITimeoutError",
    "APIConnectionError",
    "RateLimitError",
    "InternalServerError",
})
_NON_RETRYABLE_EXC_NAMES = frozenset({
    "AuthenticationError",
    "PermissionDeniedError",
    "NotFoundError",
    "BadRequestError",
    "UnprocessableEntityError",
})
_NON_RETRYABLE_TEXT_RE = re.compile(
    r"\b(?:401|403|404)\b"
    r"|api[\s_-]*key[\s_-]*(?:not[\s_-]*valid|invalid)"
    r"|invalid[\s_-]*api[\s_-]*key"
    r"|\bunauthenticated\b"
    r"|\bpermission[\s_-]*denied\b"
    r"|\bnot[\s_-]*found\b",
    flags=re.IGNORECASE,
)
_RETRYABLE_TEXT_RE = re.compile(
    r"\b(?:408|429|500|502|503|504)\b"
    r"|\brate[\s_-]*limit(?:ed|s|ing)?\b"
    r"|\btoo\s+many\s+requests\b"
    r"|\bresource[\s_-]*exhausted\b"
    r"|\bdeadline[\s_-]*exceeded\b"
    r"|\b(?:timed?\s*out|timeout)\b"
    r"|\bservice[\s_-]*unavailable\b"
    r"|\boverloaded\b",
    flags=re.IGNORECASE,
)


def _extract_status_code(exc: Exception) -> int | None:
    for candidate in (
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            return candidate
    return None


def _is_retryable_provider_error(exc: Exception, message: str) -> bool:
    status_code = _extract_status_code(exc)
    if status_code is not None:
        if status_code in _NON_RETRYABLE_HTTP_STATUS:
            return False
        if status_code in _RETRYABLE_HTTP_STATUS:
            return True

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    exc_name = type(exc).__name__
    if exc_name in _NON_RETRYABLE_EXC_NAMES:
        return False
    if exc_name in _RETRYABLE_EXC_NAMES:
        return True

    if _NON_RETRYABLE_TEXT_RE.search(message) and not _RETRYABLE_TEXT_RE.search(message):
        return False
    return bool(_RETRYABLE_TEXT_RE.search(message))


def _safe_token_count(usage: Any, attr: str) -> int:
    if usage is None:
        return 0
    try:
        raw = getattr(usage, attr, 0)
    except Exception:
        return 0
    if raw is None or isinstance(raw, bool):
        return 0
    if isinstance(raw, float) and not math.isfinite(raw):
        return 0
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned or len(cleaned) > 20:
            return 0
        raw = cleaned
    try:
        value = int(raw)
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(0, value)


def _safe_usage_tokens(response: Any, usage_attr: str, input_attr: str, output_attr: str) -> tuple[int, int]:
    try:
        usage = getattr(response, usage_attr, None)
    except Exception:
        return 0, 0
    return _safe_token_count(usage, input_attr), _safe_token_count(usage, output_attr)


def _extract_openai_content_text(content: Any) -> tuple[str | None, bool]:
    """Return (non_empty_text_or_None, shape_valid) for OpenAI-compatible message.content."""
    if content is None:
        return None, True
    if isinstance(content, str):
        return (content if content.strip() else None), True
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") not in (None, "text", "output_text"):
                    continue
                val = part.get("text")
            else:
                ptype = getattr(part, "type", None)
                if ptype not in (None, "text", "output_text"):
                    continue
                val = getattr(part, "text", None)
            if val is None:
                continue
            if not isinstance(val, str):
                return None, False
            if val.strip():
                parts.append(val)
        joined = "".join(parts)
        return (joined if joined.strip() else None), True
    return None, False


def _extract_openai_completion_text(provider_name: str, completion: Any, api_key: str) -> str:
    """Validate an OpenAI-compatible completion payload and return non-empty text."""
    if completion is None:
        raise LLMProviderError(
            provider_name,
            redact_secrets("Invalid completion response shape: missing 'choices'.", [api_key]),
            retryable=False,
        )
    try:
        choices = completion.choices
    except AttributeError as exc:
        raise LLMProviderError(
            provider_name,
            redact_secrets("Invalid completion response shape: missing 'choices'.", [api_key]),
            retryable=False,
        ) from exc
    except Exception as exc:
        msg = redact_secrets(f"Failed to read completion choices: {exc}", [api_key])
        raise LLMProviderError(provider_name, msg, retryable=True) from exc

    if choices is None:
        raise LLMProviderError(
            provider_name,
            redact_secrets("Provider returned null 'choices' in completion response.", [api_key]),
            retryable=True,
        )
    if not isinstance(choices, (list, tuple)):
        raise LLMProviderError(
            provider_name,
            redact_secrets(
                f"Invalid completion response shape: 'choices' is {type(choices).__name__}.",
                [api_key],
            ),
            retryable=False,
        )
    if len(choices) == 0:
        raise LLMProviderError(
            provider_name,
            redact_secrets("Provider returned an empty 'choices' list.", [api_key]),
            retryable=True,
        )

    first = choices[0]
    if first is None:
        raise LLMProviderError(
            provider_name,
            redact_secrets("Invalid completion response shape: first choice missing 'message'.", [api_key]),
            retryable=False,
        )
    try:
        message = first.message
    except AttributeError as exc:
        raise LLMProviderError(
            provider_name,
            redact_secrets("Invalid completion response shape: first choice missing 'message'.", [api_key]),
            retryable=False,
        ) from exc
    except Exception as exc:
        msg = redact_secrets(f"Failed to read completion message: {exc}", [api_key])
        raise LLMProviderError(provider_name, msg, retryable=True) from exc

    if message is None:
        raise LLMProviderError(
            provider_name,
            redact_secrets("Invalid completion response shape: choice message missing 'content'.", [api_key]),
            retryable=False,
        )
    try:
        raw_content = message.content
    except AttributeError as exc:
        raise LLMProviderError(
            provider_name,
            redact_secrets("Invalid completion response shape: choice message missing 'content'.", [api_key]),
            retryable=False,
        ) from exc
    except Exception as exc:
        msg = redact_secrets(f"Failed to read completion content: {exc}", [api_key])
        raise LLMProviderError(provider_name, msg, retryable=True) from exc

    text, shape_valid = _extract_openai_content_text(raw_content)
    if not shape_valid:
        raise LLMProviderError(
            provider_name,
            redact_secrets(
                f"Invalid completion response shape: unsupported content type {type(raw_content).__name__}.",
                [api_key],
            ),
            retryable=False,
        )
    if not text:
        raise LLMProviderError(
            provider_name,
            redact_secrets("Provider returned empty completion content.", [api_key]),
            retryable=True,
        )
    return text


def _extract_gemini_response_text(provider_name: str, response: Any, api_key: str) -> str:
    """Validate a Gemini SDK response object and return non-empty text."""
    if response is None:
        raise LLMProviderError(
            provider_name,
            redact_secrets("Provider returned an empty response object.", [api_key]),
            retryable=True,
        )
    try:
        raw_text = response.text
    except AttributeError as exc:
        raise LLMProviderError(
            provider_name,
            redact_secrets("Invalid Gemini response shape: missing 'text' attribute.", [api_key]),
            retryable=False,
        ) from exc
    except Exception as exc:
        msg = redact_secrets(f"Failed to read Gemini response text: {exc}", [api_key])
        raise LLMProviderError(provider_name, msg, retryable=True) from exc

    if raw_text is None:
        raise LLMProviderError(
            provider_name,
            redact_secrets("Provider returned empty completion text.", [api_key]),
            retryable=True,
        )
    if not isinstance(raw_text, str):
        raise LLMProviderError(
            provider_name,
            redact_secrets(
                f"Invalid Gemini response shape: 'text' is {type(raw_text).__name__}.",
                [api_key],
            ),
            retryable=False,
        )
    if not raw_text.strip():
        raise LLMProviderError(
            provider_name,
            redact_secrets("Provider returned blank completion text.", [api_key]),
            retryable=True,
        )
    return raw_text


class GeminiProvider(BaseLLMProvider):
    """Google Gemini API via official `google-genai` SDK (free via Google AI Studio)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        name: str = "gemini",
        timeout_ms: int = 45000,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.name = name
        self.timeout_ms = timeout_ms
        self._client: Any | None = None
        self._client_owned: bool = False
        self._client_loop: asyncio.AbstractEventLoop | None = None

    @property
    def quota_identity(self) -> str:
        return f"gemini:{_api_key_fingerprint(self.api_key)}:{self.model.strip().lower()}"

    def _get_client(self) -> Any:
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if (
            self._client is not None
            and self._client_owned
            and self._client_loop is not None
            and self._client_loop.is_closed()
        ):
            self._client = None
            self._client_owned = False
            self._client_loop = None

        if self._client is None:
            from google import genai
            from google.genai import types

            http_kwargs: dict[str, Any] = {"timeout": self.timeout_ms}
            retry_options_cls = getattr(types, "HttpRetryOptions", None)
            if retry_options_cls is not None:
                http_kwargs["retry_options"] = retry_options_cls(attempts=1)
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(**http_kwargs),
            )
            self._client_owned = True
            self._client_loop = running_loop
        return self._client

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        raise_if_cancelled()
        from google.genai import types

        start = time.perf_counter()
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
        }
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        config = types.GenerateContentConfig(**config_kwargs)
        timeout_seconds = max(1.0, self.timeout_ms / 1000.0)
        cancel_event = current_cancel_event()

        try:
            client = self._get_client()
            aio_models = getattr(getattr(client, "aio", None), "models", None)
            aio_generate = getattr(aio_models, "generate_content", None)
            if callable(aio_generate):
                response = await asyncio.wait_for(
                    aio_generate(
                        model=self.model,
                        contents=user_prompt,
                        config=config,
                    ),
                    timeout=timeout_seconds,
                )
            else:
                def _call() -> Any:
                    if cancel_event is not None and cancel_event.is_set():
                        return None
                    return client.models.generate_content(
                        model=self.model,
                        contents=user_prompt,
                        config=config,
                    )

                response = await asyncio.wait_for(asyncio.to_thread(_call), timeout=timeout_seconds)
                raise_if_cancelled(cancel_event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            msg = redact_secrets(str(exc), [self.api_key])
            raise LLMProviderError(
                self.name,
                msg,
                retryable=_is_retryable_provider_error(exc, msg),
                retry_after_seconds=_extract_retry_after_seconds(exc, msg),
            ) from exc

        raise_if_cancelled(cancel_event)
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        try:
            text = _extract_gemini_response_text(self.name, response, self.api_key)
            input_tokens, output_tokens = _safe_usage_tokens(
                response, "usage_metadata", "prompt_token_count", "candidates_token_count"
            )
        except LLMProviderError:
            raise
        except Exception as exc:
            msg = redact_secrets(f"Malformed Gemini response payload: {exc}", [self.api_key])
            raise LLMProviderError(self.name, msg, retryable=False) from exc

        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=elapsed_ms,
        )


class OpenAICompatibleProvider(BaseLLMProvider):
    """Single reusable adapter for Groq, OpenRouter (:free), and local Ollama."""

    def __init__(
        self,
        *,
        name: str,
        api_key: str,
        base_url: str,
        model: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.extra_headers = extra_headers or {}
        self._client: Any | None = None

    @property
    def quota_identity(self) -> str:
        return (
            f"openai:{_normalize_endpoint(self.base_url)}:"
            f"{_api_key_fingerprint(self.api_key)}:{self.model.strip().lower()}"
        )

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self.api_key or "ollama",
                base_url=self.base_url,
                default_headers=self.extra_headers or None,
                timeout=45.0,
                max_retries=0,
            )
        return self._client

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        raise_if_cancelled()
        start = time.perf_counter()
        try:
            client = self._get_client()
        except Exception as exc:
            msg = redact_secrets(str(exc), [self.api_key])
            raise LLMProviderError(self.name, msg, retryable=False) from exc

        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            raise_if_cancelled()
            completion = await client.chat.completions.create(**kwargs)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            msg = redact_secrets(str(exc), [self.api_key])
            status_code = _extract_status_code(exc)
            # Some OpenRouter :free endpoints don't accept response_format; retry once without it via pacer.
            if (
                json_mode
                and status_code not in _RETRYABLE_HTTP_STATUS
                and ("response_format" in msg.lower() or "json_object" in msg.lower())
            ):
                kwargs.pop("response_format", None)
                raise_if_cancelled()
                await pace_active_provider_retry()
                raise_if_cancelled()
                try:
                    completion = await client.chat.completions.create(**kwargs)
                except asyncio.CancelledError:
                    raise
                except Exception as retry_exc:
                    retry_msg = redact_secrets(str(retry_exc), [self.api_key])
                    raise LLMProviderError(
                        self.name,
                        retry_msg,
                        retryable=_is_retryable_provider_error(retry_exc, retry_msg),
                        retry_after_seconds=_extract_retry_after_seconds(retry_exc, retry_msg),
                    ) from retry_exc
            else:
                raise LLMProviderError(
                    self.name,
                    msg,
                    retryable=_is_retryable_provider_error(exc, msg),
                    retry_after_seconds=_extract_retry_after_seconds(exc, msg),
                ) from exc

        raise_if_cancelled()
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        try:
            text = _extract_openai_completion_text(self.name, completion, self.api_key)
            input_tokens, output_tokens = _safe_usage_tokens(
                completion, "usage", "prompt_tokens", "completion_tokens"
            )
        except LLMProviderError:
            raise
        except Exception as exc:
            msg = redact_secrets(f"Malformed completion response payload: {exc}", [self.api_key])
            raise LLMProviderError(self.name, msg, retryable=False) from exc

        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=elapsed_ms,
        )
