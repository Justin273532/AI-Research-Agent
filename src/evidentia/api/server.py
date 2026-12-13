"""FastAPI backend exposing the EVIDENTIA research engine + live SSE streaming to the GUI."""

from __future__ import annotations

import asyncio
from collections import deque
import json
from pathlib import Path
import time
import uuid
from typing import Any, AsyncIterator
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from evidentia.api.demo_data import build_demo_report
from evidentia.config import Settings, get_settings
from evidentia.engine.pipeline import ResearchPipeline
from evidentia.evals.runner import load_benchmarks, run_eval_suite
from evidentia.models.events import ProgressEvent
from evidentia.security import is_valid_identifier, redact_secrets, sanitize_untrusted_text
from evidentia.storage.cache import ResearchCache
from evidentia.storage.database import Database
from evidentia.storage.trace_store import TraceStore

app = FastAPI(
    title="EVIDENTIA API",
    version="0.1.0",
    description="Adversarial Evidence-Graph AI Research Engine API",
)

_ALLOWED_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "testserver"})

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)

# Sliding-window rate limiter & concurrency caps (anti-DoS & quota protection)
_RATE_WINDOW_SECONDS = 60.0
_RATE_MAX_WRITES_PER_WINDOW = 20
_MAX_CONCURRENT_RESEARCH = 2
_MAX_CONCURRENT_EVALS = 1
_write_timestamps: dict[str, deque[float]] = {}
_running_research_ids: set[str] = set()
_running_eval_ids: set[str] = set()


def _extract_host_only(host_header: str) -> str:
    raw = (host_header or "").strip().lower()
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else raw
    return raw.split(":", 1)[0]


def _check_write_rate_limit(client_ip: str) -> bool:
    now = time.monotonic()
    bucket = _write_timestamps.setdefault(client_ip, deque())
    while bucket and (now - bucket[0]) > _RATE_WINDOW_SECONDS:
        bucket.popleft()
    if len(bucket) >= _RATE_MAX_WRITES_PER_WINDOW:
        return False
    bucket.append(now)
    return True


def _configured_secrets(settings: Settings) -> list[str]:
    return [
        settings.gemini_api_key,
        settings.groq_api_key,
        settings.openrouter_api_key,
        settings.tavily_api_key,
    ]


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    # 1. Host header check blocks DNS rebinding attacks against localhost
    host = _extract_host_only(request.headers.get("host", ""))
    if host and host not in _ALLOWED_LOCAL_HOSTS:
        return JSONResponse(status_code=403, content={"detail": "Forbidden host header"})

    # 2. CSRF / Cross-Site guard on state-changing requests
    if request.method in {"POST", "PUT", "DELETE", "PATCH"}:
        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sec_fetch_site == "cross-site":
            return JSONResponse(status_code=403, content={"detail": "Cross-site requests are blocked"})

        origin = (request.headers.get("origin") or "").strip()
        if origin:
            parsed_origin = urlparse(origin)
            origin_host = (parsed_origin.hostname or "").strip().lower()
            if parsed_origin.scheme not in {"http", "https"} or origin_host not in _ALLOWED_LOCAL_HOSTS:
                return JSONResponse(status_code=403, content={"detail": "Forbidden origin"})

        client_ip = request.client.host if request.client else "local"
        if not _check_write_rate_limit(client_ip):
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many requests. Wait a moment before trying again."},
            )

    response = await call_next(request)

    # 3. Security headers on every response
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = _CSP_HEADER
    return response


# In-memory live event queues for active SSE research runs (with TTL cleanup to prevent leaks)
_QUEUE_TTL_SECONDS = 300.0
_active_queues: dict[str, tuple[asyncio.Queue[ProgressEvent | None], float]] = {}

# In-memory background evaluation job registry (prevents HTTP timeouts on multi-case benchmarks)
_EVAL_JOB_TTL_SECONDS = 1800.0
_eval_jobs: dict[str, dict[str, Any]] = {}


def _cleanup_stale_state() -> None:
    now = time.monotonic()
    stale_q = [rid for rid, (_, ts) in _active_queues.items() if now - ts > _QUEUE_TTL_SECONDS]
    for rid in stale_q:
        _active_queues.pop(rid, None)

    stale_evals = [
        jid
        for jid, info in _eval_jobs.items()
        if info.get("status") != "running" and (now - info.get("updated_at", now) > _EVAL_JOB_TTL_SECONDS)
    ]
    for jid in stale_evals:
        _eval_jobs.pop(jid, None)


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=500)
    depth: str = Field(default="standard", pattern="^(quick|standard|deep)$")
    use_cache: bool = True
    enable_skeptic: bool = True

    @field_validator("topic")
    @classmethod
    def _clean_topic(cls, value: str) -> str:
        cleaned = sanitize_untrusted_text(value, max_chars=500).strip()
        if len(cleaned) < 3:
            raise ValueError("Research topic must be at least 3 characters.")
        return cleaned


class EvalRunRequest(BaseModel):
    limit: int = Field(default=3, ge=1, le=10)
    depth: str = Field(default="quick", pattern="^(quick|standard)$")
    use_cache: bool = True


def _get_storage() -> tuple[ResearchCache, TraceStore]:
    settings = get_settings()
    db = Database(settings.db_path)
    return (
        ResearchCache(db, ttl_hours=settings.evidentia_cache_ttl_hours),
        TraceStore(db),
    )


STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
WEB_DIST_DIR = Path(__file__).resolve().parents[3] / "web" / "dist"
if (WEB_DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_DIST_DIR / "assets"), name="web-assets")


@app.get("/", include_in_schema=False)
def serve_workbench_ui() -> FileResponse:
    """Serve built React Workbench (`web/dist`) if present, else fallback to zero-build HTML UI."""
    built_index = WEB_DIST_DIR / "index.html"
    if built_index.is_file():
        return FileResponse(built_index)
    return FileResponse(STATIC_INDEX)


@app.get("/api/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    cache, store = _get_storage()
    return {
        "status": "ok",
        "configured_llm_providers": settings.configured_llm_providers(),
        "tavily_enabled": bool(settings.tavily_api_key.strip()),
        "keyless_connectors": ["duckduckgo", "wikipedia", "arxiv", "hackernews"],
        "cache_stats": cache.stats(),
        "saved_runs_count": len(store.list_runs(limit=100)),
    }


@app.post("/api/demo/seed")
def seed_demo_run() -> dict[str, Any]:
    """Save the offline demo investigation into SQLite so users can inspect the full GUI immediately."""
    _, store = _get_storage()
    demo = build_demo_report()
    store.save_report(demo)
    return {"run_id": demo.run_id, "report": demo.model_dump()}


@app.post("/api/research")
async def start_research(req: ResearchRequest) -> dict[str, str]:
    settings = get_settings()
    if not settings.configured_llm_providers():
        raise HTTPException(
            status_code=400,
            detail="No free LLM API key configured in `.env`. Add GEMINI_API_KEY or GROQ_API_KEY (or click 'Open example report').",
        )

    if len(_running_research_ids) >= _MAX_CONCURRENT_RESEARCH:
        raise HTTPException(
            status_code=429,
            detail="Another research run is already in progress. Wait for it to finish before starting a new one.",
        )

    _cleanup_stale_state()
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    queue: asyncio.Queue[ProgressEvent | None] = asyncio.Queue()
    _active_queues[run_id] = (queue, time.monotonic())
    _running_research_ids.add(run_id)
    secrets = _configured_secrets(settings)

    async def _run_job() -> None:
        pipeline = ResearchPipeline.from_settings(settings)

        async def _push(ev: ProgressEvent) -> None:
            await queue.put(ev)

        try:
            await pipeline.run(
                req.topic,
                depth=req.depth,
                use_cache=req.use_cache,
                enable_skeptic=req.enable_skeptic,
                on_progress=_push,
                run_id=run_id,
            )
        except Exception as exc:
            safe_err = redact_secrets(str(exc), secrets)
            await queue.put(
                ProgressEvent(
                    run_id=run_id,
                    event_type="run_error",
                    stage="error",
                    message=safe_err[:400],
                )
            )
        finally:
            _running_research_ids.discard(run_id)
            await queue.put(None)
            if run_id in _active_queues:
                _active_queues[run_id] = (queue, time.monotonic())

    asyncio.create_task(_run_job())
    return {"run_id": run_id}


@app.get("/api/research/{run_id}/stream")
async def stream_research(run_id: str) -> StreamingResponse:
    """Server-Sent Events (SSE) stream of live ResearchSteps and Conflict alerts."""
    if not is_valid_identifier(run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id format")
    entry = _active_queues.get(run_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="No active stream for this run_id")
    queue, _ = entry

    async def event_generator() -> AsyncIterator[str]:
        try:
            while True:
                event = await queue.get()
                if event is None:
                    yield "event: end\ndata: {}\n\n"
                    break
                data = json.dumps(event.model_dump())
                yield f"event: {event.event_type}\ndata: {data}\n\n"
        finally:
            _active_queues.pop(run_id, None)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/runs")
def list_runs(limit: int = Query(default=30, ge=1, le=100)) -> list[dict[str, Any]]:
    _, store = _get_storage()
    return store.list_runs(limit=limit)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    if not is_valid_identifier(run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id format")
    _, store = _get_storage()
    report = store.get_report(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Research run not found")
    return report.model_dump()


@app.get("/api/benchmarks")
def get_benchmarks() -> list[dict[str, Any]]:
    return [b.model_dump() for b in load_benchmarks()]


@app.get("/api/evals")
def get_evals() -> list[dict[str, Any]]:
    _, store = _get_storage()
    return [e.model_dump() for e in store.list_eval_runs(limit=20)]


@app.post("/api/evals/run")
async def trigger_eval(req: EvalRunRequest) -> dict[str, Any]:
    """Launch a Golden Q&A benchmark suite in the background and return a pollable job_id."""
    settings = get_settings()
    if not settings.configured_llm_providers():
        raise HTTPException(
            status_code=400,
            detail="No free LLM API key configured in `.env`. Add GEMINI_API_KEY or GROQ_API_KEY first.",
        )

    if len(_running_eval_ids) >= _MAX_CONCURRENT_EVALS:
        raise HTTPException(
            status_code=429,
            detail="A quality check is already running. Wait for it to finish before starting another.",
        )

    _cleanup_stale_state()
    job_id = f"evaljob_{uuid.uuid4().hex[:8]}"
    _running_eval_ids.add(job_id)
    secrets = _configured_secrets(settings)
    _eval_jobs[job_id] = {
        "job_id": job_id,
        "status": "running",
        "result": None,
        "error": None,
        "updated_at": time.monotonic(),
    }

    async def _run_eval_job() -> None:
        try:
            pipeline = ResearchPipeline.from_settings(settings)
            result = await run_eval_suite(
                pipeline,
                limit=req.limit,
                depth=req.depth,
                use_cache=req.use_cache,
            )
            _eval_jobs[job_id] = {
                "job_id": job_id,
                "status": "completed",
                "result": result.model_dump(),
                "error": None,
                "updated_at": time.monotonic(),
            }
        except Exception as exc:
            _eval_jobs[job_id] = {
                "job_id": job_id,
                "status": "failed",
                "result": None,
                "error": redact_secrets(str(exc), secrets)[:400],
                "updated_at": time.monotonic(),
            }
        finally:
            _running_eval_ids.discard(job_id)

    asyncio.create_task(_run_eval_job())
    return {"job_id": job_id, "status": "running"}


@app.get("/api/evals/jobs/{job_id}")
def get_eval_job(job_id: str) -> dict[str, Any]:
    """Poll status and results of a background evaluation suite run."""
    if not is_valid_identifier(job_id):
        raise HTTPException(status_code=400, detail="Invalid job_id format")
    job = _eval_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Evaluation job not found")
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "result": job["result"],
        "error": job["error"],
    }


@app.post("/api/cache/clear")
def clear_cache(expired_only: bool = False) -> dict[str, int]:
    cache, _ = _get_storage()
    return cache.clear(expired_only=expired_only)
