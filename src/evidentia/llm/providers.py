"""Concrete $0-cost LLM provider implementations (Gemini, Groq, OpenRouter, Ollama).

Teaching note:
Notice how Groq, OpenRouter, and Ollama ALL use the exact same `OpenAICompatibleProvider`
class because the industry converged on the OpenAI Chat Completions wire protocol!
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from evidentia.llm.base import BaseLLMProvider, LLMProviderError, LLMResponse
from evidentia.security import redact_secrets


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

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=self.timeout_ms),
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
        from google.genai import types

        start = time.perf_counter()
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
        }
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        config = types.GenerateContentConfig(**config_kwargs)

        def _call() -> Any:
            client = self._get_client()
            return client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=config,
            )

        try:
            response = await asyncio.to_thread(_call)
        except Exception as exc:
            msg = redact_secrets(str(exc), [self.api_key])
            retryable = any(
                code in msg
                for code in ("429", "503", "504", "500", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED", "timeout", "Timeout")
            )
            raise LLMProviderError(self.name, msg, retryable=retryable) from exc

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        text = getattr(response, "text", None) or ""
        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)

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

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self.api_key or "ollama",
                base_url=self.base_url,
                default_headers=self.extra_headers or None,
                timeout=45.0,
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
        start = time.perf_counter()
        client = self._get_client()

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
            completion = await client.chat.completions.create(**kwargs)
        except Exception as exc:
            msg = redact_secrets(str(exc), [self.api_key])
            # Some OpenRouter :free endpoints don't accept response_format; retry once without it.
            if json_mode and ("response_format" in msg.lower() or "json_object" in msg.lower()):
                kwargs.pop("response_format", None)
                try:
                    completion = await client.chat.completions.create(**kwargs)
                except Exception as retry_exc:
                    raise LLMProviderError(
                        self.name, redact_secrets(str(retry_exc), [self.api_key]), retryable=True
                    ) from retry_exc
            else:
                retryable = any(code in msg for code in ("429", "502", "503", "500", "rate", "timeout", "Timeout"))
                raise LLMProviderError(self.name, msg, retryable=retryable) from exc

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        text = completion.choices[0].message.content or ""
        usage = getattr(completion, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=elapsed_ms,
        )
