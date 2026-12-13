"""Configuration management for EVIDENTIA using Pydantic Settings.

Loads environment variables from `.env` cleanly with sensible $0-cost defaults.
"""

from __future__ import annotations

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for LLM providers, search connectors, and caching."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Free LLM Providers (No Credit Card Required) ---
    gemini_api_key: str = Field(default="", description="Google AI Studio free API key")
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_fast_model: str = Field(default="gemini-3.5-flash-lite")

    groq_api_key: str = Field(default="", description="Groq free API key")
    groq_model: str = Field(default="llama-3.3-70b-versatile")

    openrouter_api_key: str = Field(default="", description="OpenRouter free API key")
    openrouter_model: str = Field(default="meta-llama/llama-3.3-70b-instruct:free")

    ollama_base_url: str = Field(default="", description="Optional local Ollama URL e.g. http://localhost:11434/v1")
    ollama_model: str = Field(default="llama3.2")

    # --- Free Search Providers ---
    tavily_api_key: str = Field(default="", description="Optional Tavily free key (1,000 searches/mo)")

    # --- Storage & Pipeline Settings ---
    evidentia_db_path: str = Field(default="data/evidentia.db")
    evidentia_cache_ttl_hours: int = Field(default=72, ge=1)
    evidentia_max_sources: int = Field(default=10, ge=2, le=30)
    evidentia_enable_skeptic: bool = Field(default=True)
    evidentia_http_timeout: float = Field(default=15.0, ge=3.0)

    @property
    def db_path(self) -> Path:
        path = Path(self.evidentia_db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def configured_llm_providers(self) -> list[str]:
        """Return names of LLM providers that currently have credentials configured."""
        providers: list[str] = []
        if self.gemini_api_key.strip():
            providers.append("gemini")
        if self.groq_api_key.strip():
            providers.append("groq")
        if self.openrouter_api_key.strip():
            providers.append("openrouter")
        if self.ollama_base_url.strip():
            providers.append("ollama")
        return providers


def get_settings() -> Settings:
    """Load fresh settings from environment / .env file."""
    return Settings()
