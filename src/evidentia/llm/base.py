"""LLM provider abstractions and strict structured-output helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from contextvars import ContextVar, Token
from enum import Enum
import json
import math
import re
from typing import TypeVar
from pydantic import BaseModel, Field

from evidentia.security import redact_secrets

T = TypeVar("T", bound=BaseModel)

_ACTIVE_PROVIDER_PACER: ContextVar[Callable[[], Awaitable[float]] | None] = ContextVar(
    "_ACTIVE_PROVIDER_PACER", default=None
)


def bind_active_provider_pacer(
    pacer: Callable[[], Awaitable[float]] | None,
) -> Token[Callable[[], Awaitable[float]] | None]:
    """Bind the active router pacer to the current async task for provider-internal compatibility retries."""
    return _ACTIVE_PROVIDER_PACER.set(pacer)


def reset_active_provider_pacer(token: Token[Callable[[], Awaitable[float]] | None]) -> None:
    """Restore the previous task-local provider pacer binding."""
    _ACTIVE_PROVIDER_PACER.reset(token)


async def pace_active_provider_retry() -> float:
    """Pace a provider-internal compatibility retry through the active router throttle if present."""
    pacer = _ACTIVE_PROVIDER_PACER.get()
    if pacer is None:
        return 0.0
    return await pacer()


class TaskRole(str, Enum):
    """Logical task role used by the LLMRouter to pick the best $0 provider."""

    FAST_EXTRACT = "fast_extract"  # Query planning, atomic claim extraction (Groq -> Gemini Lite)
    DEEP_REASON = "deep_reason"    # Conflict arbitration, report synthesis, eval judge (Gemini Flash -> OpenRouter)


class LLMResponse(BaseModel):
    """Normalized response returned by every provider implementation."""

    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


class LLMProviderError(RuntimeError):
    """Raised when a provider call fails (rate limit, auth, network, etc.)."""

    def __init__(
        self,
        provider: str,
        message: str,
        retryable: bool = True,
        retry_after_seconds: float | None = None,
    ) -> None:
        safe_msg = redact_secrets(message)
        super().__init__(f"[{provider}] {safe_msg}")
        self.provider = provider
        self.retryable = retryable
        if retry_after_seconds is not None and (
            isinstance(retry_after_seconds, bool)
            or not isinstance(retry_after_seconds, (int, float))
            or not math.isfinite(retry_after_seconds)
            or retry_after_seconds < 0
        ):
            retry_after_seconds = None
        self.retry_after_seconds: float | None = (
            float(retry_after_seconds) if retry_after_seconds is not None else None
        )


class BaseLLMProvider(ABC):
    """Strategy interface implemented by Gemini, Groq, OpenRouter, Ollama, and Mock providers."""

    name: str
    model: str

    @property
    def quota_identity(self) -> str:
        """Process-local quota bucket key shared by routers targeting the same provider account/model."""
        return f"{self.name.strip().lower()}:{self.model.strip().lower()}"

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Execute a single completion request asynchronously."""


_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})([^\r\n]*)$")
_PROSE_BRACKET_LABEL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 _-]{0,31}$")
_JSON_LIKE_WORDS = frozenset({"nan", "inf", "infinity", "true", "false", "null", "undefined"})


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"Non-standard JSON constant is not allowed: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number is not allowed: {token}")
    return value


def _is_plain_prose_bracket_label(inner: str) -> bool:
    """Return True only for short plain-word prose labels like 'note' or 'draft', not JSON tokens."""
    trimmed = inner.strip()
    if not trimmed or trimmed.lower() in _JSON_LIKE_WORDS:
        return False
    return bool(_PROSE_BRACKET_LABEL_RE.fullmatch(trimmed))


_STRICT_JSON_DECODER = json.JSONDecoder(
    parse_float=_parse_finite_float,
    parse_constant=_reject_json_constant,
)


def _try_parse_exact_json_container(text: str) -> str | None:
    """Return stripped JSON text iff `text` is one complete JSON object or array."""
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        value, end = _STRICT_JSON_DECODER.raw_decode(stripped, 0)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(value, (dict, list)):
        return None
    if stripped[end:].strip():
        return None
    return stripped[:end]


def _split_top_level_fences(text: str) -> list[tuple[str, str, str, bool]]:
    """Split text into top-level ('prose', '', body, True) and ('fence', info, body, closed) segments."""
    segments: list[tuple[str, str, str, bool]] = []
    prose_buf: list[str] = []
    fence_char = ""
    fence_len = 0
    fence_info = ""
    fence_buf: list[str] = []

    for line in text.splitlines(keepends=True):
        if fence_len == 0:
            match = _FENCE_OPEN_RE.match(line.rstrip("\r\n"))
            if match:
                marker = match.group(1)
                info = match.group(2)
                # Backtick fence info strings cannot contain backticks (inline code span instead).
                if marker[0] == "`" and "`" in info:
                    prose_buf.append(line)
                    continue
                if prose_buf:
                    segments.append(("prose", "", "".join(prose_buf), True))
                    prose_buf = []
                fence_char = marker[0]
                fence_len = len(marker)
                fence_info = info.strip()
                fence_buf = []
                continue
            prose_buf.append(line)
        else:
            stripped_line = line.strip()
            if (
                stripped_line
                and set(stripped_line) == {fence_char}
                and len(stripped_line) >= fence_len
            ):
                segments.append(("fence", fence_info, "".join(fence_buf), True))
                fence_char = ""
                fence_len = 0
                fence_info = ""
                fence_buf = []
                continue
            fence_buf.append(line)

    if fence_len > 0:
        segments.append(("fence", fence_info, "".join(fence_buf), False))
    elif prose_buf:
        segments.append(("prose", "", "".join(prose_buf), True))
    return segments


def _scan_prose_json_candidates(text: str) -> tuple[list[str], str, str]:
    """Scan prose for top-level JSON containers; skip inline code spans and reject broken JSON."""
    candidates: list[str] = []
    outside_chunks: list[str] = []
    last_tail = ""
    n = len(text)
    pos = 0
    chunk_start = 0

    while pos < n:
        ch = text[pos]
        if ch == "`":
            tick_end = pos
            while tick_end < n and text[tick_end] == "`":
                tick_end += 1
            ticks = text[pos:tick_end]
            close_idx = text.find(ticks, tick_end)
            if close_idx != -1:
                outside_chunks.append(text[chunk_start:pos])
                pos = close_idx + len(ticks)
                chunk_start = pos
            else:
                pos = tick_end
            continue
        if ch not in "{[":
            pos += 1
            continue

        try:
            value, end = _STRICT_JSON_DECODER.raw_decode(text, pos)
        except (json.JSONDecodeError, ValueError) as exc:
            if ch == "{":
                raise ValueError("Malformed or truncated JSON object in response.") from exc
            close_idx = text.find("]", pos + 1)
            if close_idx == -1 or not _is_plain_prose_bracket_label(text[pos + 1 : close_idx]):
                raise ValueError("Malformed or truncated JSON array in response.") from exc
            pos = close_idx + 1
            continue

        if isinstance(value, (dict, list)):
            outside_chunks.append(text[chunk_start:pos])
            candidates.append(text[pos:end])
            pos = end
            chunk_start = end
            last_tail = text[end:]
        else:
            pos = end

    outside_chunks.append(text[chunk_start:])
    return candidates, "".join(outside_chunks), last_tail


def extract_json_payload(raw_text: str) -> str:
    """Extract one valid outer JSON object/array without misreading embedded Markdown fences."""
    if not isinstance(raw_text, str):
        raise ValueError("Expected string response for structured JSON extraction.")

    cleaned = raw_text.lstrip("\ufeff").strip()
    if not cleaned:
        raise ValueError("Empty response; expected JSON payload.")

    # 1. Always try a direct, single complete outer JSON document first.
    exact_root = _try_parse_exact_json_container(cleaned)
    if exact_root is not None:
        return exact_root

    if cleaned[0] == "{":
        raise ValueError("Malformed, truncated, or multi-object raw JSON payload.")
    if cleaned[0] == "[":
        close_idx = cleaned.find("]")
        if close_idx == -1 or not _is_plain_prose_bracket_label(cleaned[1:close_idx]):
            raise ValueError("Malformed, truncated, or multi-payload raw JSON array.")

    # 2. Check top-level Markdown code fences without ever extracting from non-JSON code samples.
    segments = _split_top_level_fences(cleaned)
    has_fences = any(kind == "fence" for kind, _, _, _ in segments)
    if has_fences:
        candidates: list[str] = []
        outside_prose: list[str] = []
        last_tail = ""

        for kind, info, body, closed in segments:
            if kind == "fence":
                if not closed:
                    raise ValueError("Unclosed Markdown code fence in structured response.")
                lang = info.split()[0].lower() if info else ""
                if lang in {"", "json"}:
                    exact = _try_parse_exact_json_container(body)
                    if exact is not None:
                        candidates.append(exact)
                    elif lang == "json":
                        raise ValueError("Malformed or multi-object JSON inside ```json fence.")
                # Non-JSON fences (e.g., ```python, ```js) are treated strictly as code samples.
            else:
                prose_candidates, remaining, tail = _scan_prose_json_candidates(body)
                candidates.extend(prose_candidates)
                outside_prose.append(remaining)
                if prose_candidates:
                    last_tail = tail

        if len(candidates) == 0:
            raise ValueError("No valid JSON payload found outside code samples.")
        if len(candidates) > 1:
            raise ValueError("Ambiguous response: multiple JSON payloads found.")
        outside_text = "".join(outside_prose)
        if "}" in outside_text or last_tail.lstrip().startswith(("}", "]")):
            raise ValueError("Malformed trailing JSON delimiter outside fenced payload.")
        return candidates[0]

    # 3. Unfenced prose wrapping a single JSON object or array.
    candidates, outside_text, last_tail = _scan_prose_json_candidates(cleaned)
    if len(candidates) == 0:
        raise ValueError("No valid JSON payload found in response.")
    if len(candidates) > 1:
        raise ValueError("Ambiguous response: multiple JSON payloads found.")
    if "}" in outside_text or last_tail.lstrip().startswith(("}", "]")):
        raise ValueError("Malformed trailing JSON delimiter in response.")
    return candidates[0]


def parse_structured_output(raw_text: str, schema: type[T]) -> T:
    """Validate raw LLM text against a Pydantic v2 schema."""
    payload = extract_json_payload(raw_text)
    data = json.loads(
        payload,
        parse_float=_parse_finite_float,
        parse_constant=_reject_json_constant,
    )
    return schema.model_validate(data)
