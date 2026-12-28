"""Cooperative cancellation context shared across research pipelines, providers, and worker threads."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar, Token
import threading
from typing import Iterator

_ACTIVE_CANCEL_EVENT: ContextVar[threading.Event | None] = ContextVar(
    "_ACTIVE_CANCEL_EVENT", default=None
)


def current_cancel_event() -> threading.Event | None:
    """Return the active cooperative cancel event bound to the current async task, if any."""
    return _ACTIVE_CANCEL_EVENT.get()


def is_cancelled(cancel_event: threading.Event | None = None) -> bool:
    """Return True if either the explicit cancel event or active task cancel event is set."""
    if cancel_event is not None and cancel_event.is_set():
        return True
    active = _ACTIVE_CANCEL_EVENT.get()
    return active is not None and active.is_set()


def raise_if_cancelled(
    cancel_event: threading.Event | None = None,
    message: str = "Research run cancelled.",
) -> None:
    """Raise `asyncio.CancelledError` immediately when cooperative cancellation is set."""
    if is_cancelled(cancel_event):
        raise asyncio.CancelledError(message)


def bind_cancel_event(cancel_event: threading.Event | None) -> Token[threading.Event | None]:
    """Bind `cancel_event` to the current async task's context."""
    return _ACTIVE_CANCEL_EVENT.set(cancel_event)


def reset_cancel_event(token: Token[threading.Event | None]) -> None:
    """Restore the previous cooperative cancel event binding."""
    _ACTIVE_CANCEL_EVENT.reset(token)


@contextmanager
def cancellation_scope(cancel_event: threading.Event | None) -> Iterator[threading.Event | None]:
    """Bind `cancel_event` to the active async context for the duration of a research run."""
    if cancel_event is None:
        yield _ACTIVE_CANCEL_EVENT.get()
        return
    token = _ACTIVE_CANCEL_EVENT.set(cancel_event)
    try:
        yield cancel_event
    finally:
        _ACTIVE_CANCEL_EVENT.reset(token)
