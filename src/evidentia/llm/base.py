"""LLM provider abstractions and strict structured-output helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
import json
import re
from typing import TypeVar
from pydantic import BaseModel, Field

from evidentia.security import redact_secrets

T = TypeVar("T", bound=BaseModel)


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

    def __init__(self, provider: str, message: str, retryable: bool = True) -> None:
        safe_msg = redact_secrets(message)
        super().__init__(f"[{provider}] {safe_msg}")
        self.provider = provider
        self.retryable = retryable


class BaseLLMProvider(ABC):
    """Strategy interface implemented by Gemini, Groq, OpenRouter, Ollama, and Mock providers."""

    name: str
    model: str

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


def extract_json_payload(raw_text: str) -> str:
    """Robustly strip markdown code fences and isolate the JSON object/array."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # If the model added prose before/after the JSON object, extract outermost braces.
    first_obj = cleaned.find("{")
    last_obj = cleaned.rfind("}")
    first_arr = cleaned.find("[")
    last_arr = cleaned.rfind("]")

    if first_obj != -1 and (first_arr == -1 or first_obj < first_arr) and last_obj > first_obj:
        return cleaned[first_obj : last_obj + 1]
    if first_arr != -1 and last_arr > first_arr:
        return cleaned[first_arr : last_arr + 1]
    return cleaned


def parse_structured_output(raw_text: str, schema: type[T]) -> T:
    """Validate raw LLM text against a Pydantic v2 schema."""
    payload = extract_json_payload(raw_text)
    data = json.loads(payload)
    return schema.model_validate(data)
