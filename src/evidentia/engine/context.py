"""Shared prompt context helpers (e.g., the current date) injected into every LLM stage."""

from __future__ import annotations

from datetime import datetime, timezone


def today_iso() -> str:
    """Return today's UTC date as YYYY-MM-DD."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def current_date_line() -> str:
    """One-line date anchor so models reason about 'recent' and 'latest' relative to today,
    not relative to their training cutoff."""
    return (
        f"Today's date is {today_iso()}. Anything after your training data is unknown to you: "
        "rely on the provided evidence for recent developments and never assume your knowledge is current."
    )
