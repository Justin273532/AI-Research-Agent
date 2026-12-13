"""Typed live progress events emitted by the research pipeline.

Both the Rich CLI and the FastAPI SSE endpoint subscribe to these same events,
guaranteeing zero duplicated UI logic between terminal and web!
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable
from pydantic import BaseModel, Field

from evidentia.models.schemas import ResearchStep, utc_now_iso


class ProgressEvent(BaseModel):
    """Real-time event streamed to CLI or GUI subscribers during a run."""

    run_id: str
    event_type: str  # stage_start | step_logged | conflict_found | run_complete | run_error
    stage: str
    message: str
    timestamp: str = Field(default_factory=utc_now_iso)
    step: ResearchStep | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


ProgressCallback = Callable[[ProgressEvent], Awaitable[None] | None]
