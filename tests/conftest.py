"""Prevent accidental external network/provider calls in the offline regression suite."""

from __future__ import annotations

import socket

import pytest


@pytest.fixture(autouse=True)
def offline_test_guard(monkeypatch):
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY",
                 "OPENAI_API_KEY", "TAVILY_API_KEY", "OLLAMA_BASE_URL"):
        monkeypatch.setenv(name, "")

    def blocked_dns(*args, **kwargs):
        raise AssertionError("External DNS is disabled in offline tests")

    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def guarded_connect(self, *args, **kwargs):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            raise AssertionError("External socket connections are disabled in offline tests")
        return original_connect(self, *args, **kwargs)

    def guarded_connect_ex(self, *args, **kwargs):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            raise AssertionError("External socket connections are disabled in offline tests")
        return original_connect_ex(self, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", blocked_dns)
    monkeypatch.setattr(socket, "gethostbyname", blocked_dns)
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
