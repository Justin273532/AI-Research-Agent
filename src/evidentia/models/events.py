"""Typed live progress events emitted by the research pipeline.

Both the Rich CLI and the FastAPI SSE endpoint subscribe to these same events,
guaranteeing zero duplicated UI logic between terminal and web!
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable
from pydantic import BaseModel, Field

from evidentia.models.schemas import ResearchStep, utc_now_iso


class ProgressCounters(BaseModel):
    """Authoritative cumulative progress counters emitted by the pipeline."""

    searches: int = Field(default=0, ge=0)
    sources: int = Field(default=0, ge=0)
    claims: int = Field(default=0, ge=0)
    conflicts: int = Field(default=0, ge=0)


class ProgressEvent(BaseModel):
    """Real-time event streamed to CLI or GUI subscribers during a run."""

    run_id: str
    event_type: str  # stage_start | step_logged | conflict_found | conflicts_updated | run_complete | run_error | run_cancelled
    stage: str
    message: str
    timestamp: str = Field(default_factory=utc_now_iso)
    step: ResearchStep | None = None
    counters: ProgressCounters | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


ProgressCallback = Callable[[ProgressEvent], Awaitable[None] | None]
