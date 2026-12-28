"""Cooperative cancellation context shared across research pipelines, providers, and worker threads."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar, Token
import threading
from typing import Iterator


class RunCancelController:
    """Thread-safe cancellation controller synchronized at the SQLite commit boundary.

    Linearizes cancellation against transaction commit under a fast mutex:
    - If cancel arrives before commit, `request_cancel()` sets the event and returns True,
      and `commit_transaction()` declines to commit so SQLite rolls back cleanly.
    - If commit succeeds first, `commit_transaction()` marks the run committed and returns True,
      and any later `request_cancel()` returns False so `completed` status is preserved.
    """

    def __init__(self, event: threading.Event | None = None) -> None:
        self.event = event if event is not None else threading.Event()
        self._lock = threading.Lock()
        self._committed = False

    @property
    def is_committed(self) -> bool:
        with self._lock:
            return self._committed

    @property
    def is_cancelled(self) -> bool:
        with self._lock:
            if self._committed:
                return False
            return self.event.is_set()

    def request_cancel(self) -> bool:
        """Request cancellation; returns False if the report transaction already committed."""
        with self._lock:
            if self._committed:
                return False
            self.event.set()
            return True

    def commit_transaction(self, commit_fn: Callable[[], None]) -> bool:
        """Atomically check cancellation and execute `commit_fn()` under the commit gate."""
        with self._lock:
            if self.event.is_set():
                return False
            commit_fn()
            self._committed = True
            return True


_ACTIVE_CANCEL_CONTROLLER: ContextVar[RunCancelController | None] = ContextVar(
    "_ACTIVE_CANCEL_CONTROLLER", default=None
)


def current_cancel_controller() -> RunCancelController | None:
    """Return the active cooperative cancel controller bound to the current async task, if any."""
    return _ACTIVE_CANCEL_CONTROLLER.get()


def current_cancel_event() -> threading.Event | None:
    """Return the active cooperative cancel event bound to the current async task, if any."""
    controller = _ACTIVE_CANCEL_CONTROLLER.get()
    return controller.event if controller is not None else None


def is_cancelled(
    cancel_event: RunCancelController | threading.Event | None = None,
) -> bool:
    """Return True if either the explicit cancel handle or active task cancel controller is cancelled."""
    if isinstance(cancel_event, RunCancelController):
        if cancel_event.is_cancelled:
            return True
    elif cancel_event is not None and cancel_event.is_set():
        return True
    active = _ACTIVE_CANCEL_CONTROLLER.get()
    return active is not None and active.is_cancelled


def raise_if_cancelled(
    cancel_event: RunCancelController | threading.Event | None = None,
    message: str = "Research run cancelled.",
) -> None:
    """Raise `asyncio.CancelledError` immediately when cooperative cancellation is set."""
    if is_cancelled(cancel_event):
        raise asyncio.CancelledError(message)


def bind_cancel_event(
    cancel_event: RunCancelController | threading.Event | None,
) -> Token[RunCancelController | None]:
    """Bind a cancel controller or event to the current async task's context."""
    if cancel_event is None:
        return _ACTIVE_CANCEL_CONTROLLER.set(None)
    if isinstance(cancel_event, RunCancelController):
        return _ACTIVE_CANCEL_CONTROLLER.set(cancel_event)
    active = _ACTIVE_CANCEL_CONTROLLER.get()
    if active is not None and active.event is cancel_event:
        return _ACTIVE_CANCEL_CONTROLLER.set(active)
    return _ACTIVE_CANCEL_CONTROLLER.set(RunCancelController(cancel_event))


def reset_cancel_event(token: Token[RunCancelController | None]) -> None:
    """Restore the previous cooperative cancel controller binding."""
    _ACTIVE_CANCEL_CONTROLLER.reset(token)


@contextmanager
def cancellation_scope(
    cancel_event: RunCancelController | threading.Event | None = None,
    *,
    ensure: bool = False,
) -> Iterator[RunCancelController | None]:
    """Bind a cancel controller to the active async context for the duration of a research run."""
    active = _ACTIVE_CANCEL_CONTROLLER.get()
    if cancel_event is None:
        if active is not None:
            yield active
            return
        if not ensure:
            yield None
            return
        controller = RunCancelController()
        token = _ACTIVE_CANCEL_CONTROLLER.set(controller)
        try:
            yield controller
        finally:
            _ACTIVE_CANCEL_CONTROLLER.reset(token)
        return

    if isinstance(cancel_event, RunCancelController):
        controller = cancel_event
    elif active is not None and active.event is cancel_event:
        controller = active
    else:
        controller = RunCancelController(cancel_event)

    token = _ACTIVE_CANCEL_CONTROLLER.set(controller)
    try:
        yield controller
    finally:
        _ACTIVE_CANCEL_CONTROLLER.reset(token)
