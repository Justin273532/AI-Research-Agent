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

    Uses a 4-state machine (`active` -> `committing` -> `committed` | `cancelled`) where the
    internal mutex is NEVER held across SQLite I/O:
    - If cancel arrives before commit begins, `request_cancel_async()` / `try_request_cancel()`
      transitions immediately to `cancelled` and `commit_transaction()` declines to commit so
      SQLite rolls back atomically.
    - If a commit is already executing (`committing`), `request_cancel_async()` waits for the
      commit outcome off the event loop (`asyncio.to_thread`) without blocking event-loop ticks.
      If commit succeeds, `committed` wins and `request_cancel_async()` returns False; if commit
      fails and rolls back, `cancelled` wins and it returns True.
    """

    def __init__(self, event: threading.Event | None = None) -> None:
        self.event = event if event is not None else threading.Event()
        self._lock = threading.Lock()
        self._state: str = "active"  # active | committing | committed | cancelled
        self._cancel_pending: bool = False
        self._commit_done: threading.Event | None = None

    @property
    def is_committed(self) -> bool:
        with self._lock:
            return self._state == "committed"

    @property
    def is_cancelled(self) -> bool:
        with self._lock:
            if self._state == "committed":
                return False
            if self._state == "cancelled":
                return True
            if self._state == "committing":
                return False
            return self.event.is_set()

    def _begin_cancel_locked(self) -> tuple[bool | None, threading.Event | None]:
        """Attempt immediate state transition under `_lock` (never blocks on I/O).

        Returns `(True, None)` if cancelled, `(False, None)` if already committed, or
        `(None, commit_done)` if a commit is currently in flight.
        """
        if self._state == "committed":
            return False, None
        if self._state == "cancelled":
            self.event.set()
            return True, None
        if self._state == "committing":
            self._cancel_pending = True
            return None, self._commit_done
        self._state = "cancelled"
        self.event.set()
        return True, None

    def try_request_cancel(self) -> bool:
        """Non-blocking cancellation request safe for synchronous event-loop callbacks.

        Returns True if cancellation won immediately, False if commit is already in flight
        or committed (marking pending cancel in case an in-flight commit fails).
        """
        with self._lock:
            outcome, _ = self._begin_cancel_locked()
            return bool(outcome)

    def request_cancel(self) -> bool:
        """Synchronous cancellation request (for worker threads / non-event-loop callers)."""
        with self._lock:
            outcome, commit_done = self._begin_cancel_locked()
        if outcome is not None:
            return outcome
        if commit_done is not None:
            commit_done.wait()
        with self._lock:
            if self._state == "committed":
                return False
            self._state = "cancelled"
            self.event.set()
            return True

    async def request_cancel_async(self) -> bool:
        """Async cancellation request that never blocks the event loop and resists repeated cancels."""
        with self._lock:
            outcome, commit_done = self._begin_cancel_locked()
        if outcome is not None:
            return outcome
        if commit_done is not None:
            wait_future = asyncio.ensure_future(asyncio.to_thread(commit_done.wait))
            wait_future.add_done_callback(
                lambda fut: fut.exception() if not fut.cancelled() else None
            )
            while not wait_future.done():
                try:
                    await asyncio.shield(wait_future)
                except asyncio.CancelledError:
                    # Wait off-loop until the in-flight commit definitively commits or rolls back.
                    continue
        with self._lock:
            if self._state == "committed":
                return False
            self._state = "cancelled"
            self.event.set()
            return True

    def commit_transaction(self, commit_fn: Callable[[], None]) -> bool:
        """Claim the commit boundary and execute `commit_fn()` without holding `_lock` across I/O."""
        with self._lock:
            if self._state != "active" or self.event.is_set():
                self._state = "cancelled"
                return False
            self._state = "committing"
            commit_done = threading.Event()
            self._commit_done = commit_done

        try:
            commit_fn()
        except BaseException:
            with self._lock:
                if self._cancel_pending or self.event.is_set():
                    self._state = "cancelled"
                    self.event.set()
                else:
                    self._state = "active"
                self._commit_done = None
                commit_done.set()
            raise

        with self._lock:
            self._state = "committed"
            self._commit_done = None
            commit_done.set()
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
