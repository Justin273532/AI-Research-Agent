"""FastAPI backend exposing the EVIDENTIA research engine + live SSE streaming to the GUI."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import stat
import threading
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from evidentia.api.demo_data import build_demo_report
from evidentia.cancellation import RunCancelController, cancellation_scope
from evidentia.config import Settings, get_settings
from evidentia.engine.context import today_iso
from evidentia.engine.pipeline import ResearchPipeline
from evidentia.evals.runner import load_benchmarks, run_eval_suite
from evidentia.models.events import ProgressEvent
from evidentia.security import (
    ALLOWED_LOCAL_REQUEST_HOSTS,
    is_allowed_local_origin,
    is_valid_identifier,
    parse_allowed_local_host_header,
    redact_secrets,
    sanitize_untrusted_text,
)
from evidentia.storage.cache import ResearchCache
from evidentia.storage.database import Database
from evidentia.storage.trace_store import TraceStore

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    try:
        yield
    finally:
        _cancel_housekeeping_timer()
        for live in tuple(_live_runs.values()):
            if not live.is_terminal:
                live.request_cancel()
        for task in tuple(_background_tasks):
            if not task.done():
                task.cancel()


app = FastAPI(
    title="EVIDENTIA API",
    version="0.1.0",
    description="Adversarial Evidence-Graph AI Research Engine API",
    lifespan=_lifespan,
)

_ALLOWED_LOCAL_HOSTS = ALLOWED_LOCAL_REQUEST_HOSTS
_ALLOWED_DEV_ORIGINS = frozenset({
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://[::1]:5173",
})

app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(_ALLOWED_DEV_ORIGINS),
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Last-Event-ID"],
)

_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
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
_RATE_MAX_TRACKED_CLIENTS = 1024
_MAX_CONCURRENT_RESEARCH = 2
_MAX_CONCURRENT_EVALS = 1
_write_timestamps: dict[str, deque[float]] = {}
_running_eval_ids: set[str] = set()


def _monotonic() -> float:
    """Monotonic clock indirection so offline tests can advance time deterministically."""
    return time.monotonic()

# Strong references to fire-and-forget tasks. asyncio only keeps weak references to tasks,
# so an unreferenced background task can be garbage-collected mid-run.
_background_tasks: set[asyncio.Task[Any]] = set()


def _spawn_background(coro: Any) -> asyncio.Task[Any]:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


def _prune_write_rate_limiter(now: float) -> int:
    """Evict expired timestamps and remove empty client buckets from the rate limiter."""
    evicted_keys = 0
    for ip in list(_write_timestamps.keys()):
        bucket = _write_timestamps.get(ip)
        if bucket is None:
            continue
        while bucket and (now - bucket[0]) > _RATE_WINDOW_SECONDS:
            bucket.popleft()
        if not bucket:
            _write_timestamps.pop(ip, None)
            evicted_keys += 1
    return evicted_keys


def _check_write_rate_limit(client_ip: str) -> bool:
    now = _monotonic()
    _prune_write_rate_limiter(now)
    bucket = _write_timestamps.get(client_ip)
    if bucket is None:
        if len(_write_timestamps) >= _RATE_MAX_TRACKED_CLIENTS:
            return False
        bucket = deque()
        _write_timestamps[client_ip] = bucket
    if len(bucket) >= _RATE_MAX_WRITES_PER_WINDOW:
        return False
    bucket.append(now)
    _schedule_housekeeping()
    return True


def _configured_secrets(settings: Settings) -> list[str]:
    return [
        settings.gemini_api_key,
        settings.groq_api_key,
        settings.openrouter_api_key,
        settings.tavily_api_key,
    ]


def _apply_security_headers(response: Response) -> Response:
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = _CSP_HEADER
    return response


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    # 1. Host header check blocks DNS rebinding and malformed Host requests against localhost
    host_headers = request.headers.getlist("host")
    if len(host_headers) != 1 or parse_allowed_local_host_header(host_headers[0]) is None:
        return _apply_security_headers(
            JSONResponse(status_code=403, content={"detail": "Forbidden host header"})
        )

    # 2. CSRF / Cross-Site guard on state-changing requests
    if request.method in {"POST", "PUT", "DELETE", "PATCH"}:
        sec_fetch_sites = [v.strip().lower() for v in request.headers.getlist("sec-fetch-site")]
        if "cross-site" in sec_fetch_sites:
            return _apply_security_headers(
                JSONResponse(status_code=403, content={"detail": "Cross-site requests are blocked"})
            )

        origin_headers = request.headers.getlist("origin")
        if len(origin_headers) > 1 or (
            len(origin_headers) == 1
            and not is_allowed_local_origin(
                origin_headers[0],
                request_scheme=request.url.scheme,
                request_host_header=host_headers[0],
                allowed_dev_origins=_ALLOWED_DEV_ORIGINS,
            )
        ):
            return _apply_security_headers(
                JSONResponse(status_code=403, content={"detail": "Forbidden origin"})
            )

        client_ip = request.client.host if request.client else "local"
        if not _check_write_rate_limit(client_ip):
            return _apply_security_headers(
                JSONResponse(
                    status_code=429,
                    content={"detail": "Too many requests. Wait a moment before trying again."},
                )
            )

    try:
        response = await call_next(request)
    except Exception:
        return _apply_security_headers(
            JSONResponse(status_code=500, content={"detail": "Internal server error"})
        )

    # 3. Security headers on every response
    return _apply_security_headers(response)


# Live research runs: each keeps an append-only event log so any number of SSE clients can
# subscribe, reconnect (via Last-Event-ID), or replay a run after a page refresh.
_FINISHED_RUN_TTL_SECONDS = 600.0
_MAX_FINISHED_RUNS = 64
_SSE_KEEPALIVE_SECONDS = 15.0


_TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "cancelled"})


class LiveRun:
    """In-memory state of one research run started from the API."""

    def __init__(self, run_id: str, topic: str) -> None:
        self.run_id = run_id
        self.topic = topic
        self.status = "running"  # running | completed | failed | cancelled
        self.error: str | None = None
        self.events: list[dict[str, Any]] = []
        self.task: asyncio.Task[Any] | None = None
        self.cancel_controller = RunCancelController()
        self.cancel_event = self.cancel_controller.event
        self.cancel_requested = False
        self.started_at = time.time()
        self.updated_at = _monotonic()
        self._changed = asyncio.Event()

    @property
    def is_terminal(self) -> bool:
        return self.status in _TERMINAL_RUN_STATUSES

    @property
    def changed(self) -> asyncio.Event:
        return self._changed

    def request_cancel(self) -> bool:
        """Non-blocking cancellation request safe for synchronous event-loop callbacks."""
        if self.is_terminal:
            return False
        if not self.cancel_controller.try_request_cancel():
            return False
        self.cancel_requested = True
        return True

    async def request_cancel_async(self) -> bool:
        """Async cancellation request that waits off-loop if SQLite COMMIT is already in flight."""
        if self.is_terminal:
            return False
        if not await self.cancel_controller.request_cancel_async():
            return False
        self.cancel_requested = True
        return True

    def push(self, event: ProgressEvent) -> bool:
        if self.is_terminal:
            return False
        self.events.append(event.model_dump())
        self._touch()
        return True

    def finish(self, status: str, error: str | None = None) -> bool:
        if self.is_terminal:
            return False
        self.status = status
        self.error = error
        self._touch()
        _schedule_housekeeping()
        return True

    def _touch(self) -> None:
        self.updated_at = _monotonic()
        # Wake every current waiter, then arm a fresh event for future waiters
        previous, self._changed = self._changed, asyncio.Event()
        previous.set()

    def summary(self) -> dict[str, Any]:
        """Return run status summary (`started_at` is Unix epoch seconds)."""
        return {
            "run_id": self.run_id,
            "topic": self.topic,
            "status": self.status,
            "error": self.error,
            "event_count": len(self.events),
            "started_at": self.started_at,
        }


_live_runs: dict[str, LiveRun] = {}

# In-memory background evaluation job registry (prevents HTTP timeouts on multi-case benchmarks)
_EVAL_JOB_TTL_SECONDS = 1800.0
_MAX_FINISHED_EVAL_JOBS = 32
_eval_jobs: dict[str, dict[str, Any]] = {}

# Debounced one-shot housekeeping timer owned by the running asyncio loop (no busy loop)
_housekeeping_handle: asyncio.TimerHandle | None = None
_housekeeping_due_at: float | None = None
_housekeeping_loop: asyncio.AbstractEventLoop | None = None


def _running_research_count() -> int:
    return sum(1 for r in _live_runs.values() if r.status == "running")


def _cleanup_stale_state() -> None:
    now = _monotonic()
    _prune_write_rate_limiter(now)

    stale_runs = [
        rid
        for rid, run in _live_runs.items()
        if run.status != "running" and (now - run.updated_at) > _FINISHED_RUN_TTL_SECONDS
    ]
    for rid in stale_runs:
        _live_runs.pop(rid, None)

    finished_runs = [
        (run.updated_at, rid) for rid, run in _live_runs.items() if run.status != "running"
    ]
    if len(finished_runs) > _MAX_FINISHED_RUNS:
        finished_runs.sort()
        for _, rid in finished_runs[: len(finished_runs) - _MAX_FINISHED_RUNS]:
            _live_runs.pop(rid, None)

    stale_evals = [
        jid
        for jid, info in _eval_jobs.items()
        if info.get("status") != "running"
        and jid not in _running_eval_ids
        and (now - float(info.get("updated_at", now))) > _EVAL_JOB_TTL_SECONDS
    ]
    for jid in stale_evals:
        _eval_jobs.pop(jid, None)

    finished_evals = [
        (float(info.get("updated_at", now)), jid)
        for jid, info in _eval_jobs.items()
        if info.get("status") != "running" and jid not in _running_eval_ids
    ]
    if len(finished_evals) > _MAX_FINISHED_EVAL_JOBS:
        finished_evals.sort()
        for _, jid in finished_evals[: len(finished_evals) - _MAX_FINISHED_EVAL_JOBS]:
            _eval_jobs.pop(jid, None)


def _next_housekeeping_due(now: float) -> float | None:
    """Return the earliest monotonic deadline when any tracked entry expires, or None."""
    earliest: float | None = None

    def _consider(ts: float) -> None:
        nonlocal earliest
        if earliest is None or ts < earliest:
            earliest = ts

    for bucket in _write_timestamps.values():
        if bucket:
            _consider(bucket[0] + _RATE_WINDOW_SECONDS)
    for run in _live_runs.values():
        if run.status != "running":
            _consider(run.updated_at + _FINISHED_RUN_TTL_SECONDS)
    for jid, info in _eval_jobs.items():
        if info.get("status") != "running" and jid not in _running_eval_ids:
            _consider(float(info.get("updated_at", now)) + _EVAL_JOB_TTL_SECONDS)

    return earliest


def _cancel_housekeeping_timer() -> None:
    global _housekeeping_handle, _housekeeping_due_at, _housekeeping_loop
    if _housekeeping_handle is not None:
        _housekeeping_handle.cancel()
        _housekeeping_handle = None
    _housekeeping_due_at = None
    _housekeeping_loop = None


def _schedule_housekeeping() -> None:
    """Arm one debounced event-loop timer for the next expiry; stops completely when idle."""
    global _housekeeping_handle, _housekeeping_due_at, _housekeeping_loop
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return

    if _housekeeping_loop is not loop:
        _cancel_housekeeping_timer()

    now = _monotonic()
    due = _next_housekeeping_due(now)
    if due is None:
        _cancel_housekeeping_timer()
        return

    if (
        _housekeeping_handle is not None
        and not _housekeeping_handle.cancelled()
        and _housekeeping_due_at is not None
        and _housekeeping_due_at <= due
    ):
        return

    _cancel_housekeeping_timer()
    delay = max(0.0, due - now) + 0.05
    _housekeeping_due_at = due
    _housekeeping_loop = loop
    _housekeeping_handle = loop.call_later(delay, _on_housekeeping_timer)


def _on_housekeeping_timer() -> None:
    global _housekeeping_handle, _housekeeping_due_at, _housekeeping_loop
    _housekeeping_handle = None
    _housekeeping_due_at = None
    _housekeeping_loop = None
    _cleanup_stale_state()
    _schedule_housekeeping()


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


_STORAGE_CACHE_MAX_ENTRIES = 32
_storage_cache_lock = threading.Lock()
_storage_key_locks: dict[tuple[str, int], threading.Lock] = {}
_storage_cache: dict[
    tuple[str, int],
    tuple[tuple[int, int] | None, Database, ResearchCache, TraceStore],
] = {}


def _storage_file_signature(db_path: Path) -> tuple[int, int] | None:
    if str(db_path) == ":memory:":
        return None
    try:
        st = os.lstat(db_path)
    except OSError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
        return None
    return (st.st_dev, st.st_ino)


def _get_storage_key_lock(cache_key: tuple[str, int]) -> threading.Lock:
    with _storage_cache_lock:
        lock = _storage_key_locks.get(cache_key)
        if lock is None:
            if len(_storage_key_locks) >= _STORAGE_CACHE_MAX_ENTRIES:
                for key in list(_storage_key_locks):
                    if not _storage_key_locks[key].locked():
                        _storage_key_locks.pop(key, None)
                        _storage_cache.pop(key, None)
                        if len(_storage_key_locks) < _STORAGE_CACHE_MAX_ENTRIES:
                            break
            lock = threading.Lock()
            _storage_key_locks[cache_key] = lock
        return lock


def clear_storage_cache() -> None:
    """Clear memoized per-DB storage handles (primarily for tests)."""
    with _storage_cache_lock:
        _storage_cache.clear()
        for key in list(_storage_key_locks):
            if not _storage_key_locks[key].locked():
                _storage_key_locks.pop(key, None)


def _get_storage() -> tuple[ResearchCache, TraceStore]:
    """Return a per-canonical-DB `(ResearchCache, TraceStore)` pair without sharing SQLite connections.

    Each operation still opens and closes its own thread-owned `sqlite3.Connection` via
    `Database.connect()`. Per-key locking with double-checked publication guarantees concurrent
    initial requests receive the exact same `(ResearchCache, TraceStore)` pair so housekeeping
    state is shared, while distinct database paths and deleted/replaced (new inode) files remain
    strictly isolated.
    """
    settings = get_settings()
    db_path = settings.db_path
    ttl_hours = settings.evidentia_cache_ttl_hours
    if str(db_path) == ":memory:":
        db = Database(db_path)
        return ResearchCache(db, ttl_hours=ttl_hours), TraceStore(db)

    cache_key = (os.path.realpath(str(db_path)), ttl_hours)
    sig = _storage_file_signature(db_path)
    if sig is not None:
        with _storage_cache_lock:
            cached = _storage_cache.get(cache_key)
            if cached is not None and cached[0] == sig:
                return cached[2], cached[3]

    key_lock = _get_storage_key_lock(cache_key)
    with key_lock:
        sig = _storage_file_signature(db_path)
        if sig is not None:
            with _storage_cache_lock:
                cached = _storage_cache.get(cache_key)
                if cached is not None and cached[0] == sig:
                    return cached[2], cached[3]

        db = Database.for_path(db_path)
        cache = ResearchCache(db, ttl_hours=ttl_hours)
        store = TraceStore(db)
        sig_after = _storage_file_signature(db_path)
        if sig_after is not None:
            with _storage_cache_lock:
                existing = _storage_cache.get(cache_key)
                if existing is not None and existing[0] == sig_after:
                    return existing[2], existing[3]
                if len(_storage_cache) >= _STORAGE_CACHE_MAX_ENTRIES:
                    oldest_key = next(iter(_storage_cache))
                    _storage_cache.pop(oldest_key, None)
                _storage_cache[cache_key] = (sig_after, db, cache, store)
        return cache, store


STATIC_DIR = Path(__file__).parent / "static"
STATIC_INDEX = STATIC_DIR / "index.html"
if (STATIC_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="web-assets")

_NON_SPA_TOP_SEGMENTS = frozenset({"api", "assets", "docs", "redoc", "openapi.json", ".well-known"})
_ALLOWED_HTML_FETCH_DESTS = frozenset({"", "document", "iframe", "nested-document"})


def _parse_accept_quality(params: list[str]) -> float | None:
    """Parse an RFC 9110 `q=` parameter from media-range params; returns None if malformed."""
    q_value = 1.0
    for param in params:
        key, sep, val = param.partition("=")
        if sep and key.strip().lower() == "q":
            try:
                parsed = float(val.strip())
            except ValueError:
                return None
            if not (0.0 <= parsed <= 1.0):
                return None
            q_value = parsed
    return q_value


def _append_vary_headers(response: Response, *header_names: str) -> None:
    """Append Vary header tokens without duplicating or overwriting existing values (e.g. Origin)."""
    existing_raw = response.headers.get("Vary", "")
    tokens = [tok.strip() for tok in existing_raw.split(",") if tok.strip()]
    seen = {tok.lower() for tok in tokens}
    for name in header_names:
        if name.lower() not in seen:
            tokens.append(name)
            seen.add(name.lower())
    if tokens:
        response.headers["Vary"] = ", ".join(tokens)


def _accepts_html(accept_header: str) -> bool:
    """Return True only when the client explicitly accepts `text/html` (`q > 0`) without preferring JSON."""
    if not accept_header:
        return False
    text_html_q: float | None = None
    text_html_rejected = False
    json_q: float | None = None
    for raw_item in accept_header.split(","):
        parts = [p.strip() for p in raw_item.split(";") if p.strip()]
        if not parts:
            continue
        media = parts[0].lower()
        q_val = _parse_accept_quality(parts[1:])
        if q_val is None:
            continue
        if media == "text/html":
            if q_val <= 0.0:
                text_html_rejected = True
            text_html_q = q_val if text_html_q is None else max(text_html_q, q_val)
        elif media == "application/json" or (media.startswith("application/") and media.endswith("+json")):
            json_q = q_val if json_q is None else max(json_q, q_val)
    if text_html_rejected or text_html_q is None or text_html_q <= 0.0:
        return False
    if json_q is not None and json_q > text_html_q:
        return False
    return True


def _is_eligible_spa_not_found_path(request: Request) -> bool:
    """Return True if the request path is a safe user-facing SPA page route (not API or static asset)."""
    raw_path_bytes = request.scope.get("raw_path")
    if isinstance(raw_path_bytes, (bytes, bytearray)):
        raw_path_str = raw_path_bytes.decode("latin-1", errors="ignore").lower()
        if any(tok in raw_path_str for tok in ("%2e", "%2f", "%5c", "%00", "..", "\\")):
            return False

    path = request.url.path or ""
    if not path.startswith("/") or "\\" in path or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in path):
        return False

    segments = [seg for seg in path.split("/") if seg]
    if not segments:
        return False
    if any(seg in {".", ".."} for seg in segments):
        return False
    if segments[0].lower() in _NON_SPA_TOP_SEGMENTS:
        return False
    # Reject file/asset-like paths (e.g. /favicon.ico, /robots.txt, /foo/bar.js, /.env)
    if "." in segments[-1]:
        return False
    return True


def _is_eligible_spa_not_found_request(request: Request) -> bool:
    """Return True only for browser HTML GET navigations to unknown non-API/non-asset paths."""
    if request.method != "GET":
        return False
    if not STATIC_INDEX.is_file():
        return False
    if not _is_eligible_spa_not_found_path(request):
        return False
    sec_fetch_dest = (request.headers.get("sec-fetch-dest") or "").strip().lower()
    if sec_fetch_dest not in _ALLOWED_HTML_FETCH_DESTS:
        return False
    return _accepts_html(request.headers.get("accept") or "")


@app.exception_handler(StarletteHTTPException)
async def spa_aware_http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> Response:
    """Render the SPA not-found shell (with true HTTP 404) for eligible browser HTML GET routes."""
    if exc.status_code == 404 and request.method == "GET" and _is_eligible_spa_not_found_path(request):
        if _is_eligible_spa_not_found_request(request):
            response: Response = FileResponse(
                STATIC_INDEX,
                status_code=404,
                headers={"Cache-Control": "no-cache"},
            )
        else:
            response = await http_exception_handler(request, exc)
            response.headers["Cache-Control"] = "no-cache"
        _append_vary_headers(response, "Accept", "Sec-Fetch-Dest")
        return response
    return await http_exception_handler(request, exc)


def _serve_spa() -> FileResponse:
    return FileResponse(STATIC_INDEX, headers={"Cache-Control": "no-cache"})


@app.get("/", include_in_schema=False)
def serve_workbench_ui() -> FileResponse:
    """Serve the compiled React Workbench (built from `web/` into the package's static folder)."""
    return _serve_spa()


@app.get("/history", include_in_schema=False)
@app.get("/quality", include_in_schema=False)
def serve_spa_page() -> FileResponse:
    return _serve_spa()


@app.get("/runs/{run_id}", include_in_schema=False)
def serve_spa_run_page(run_id: str) -> FileResponse:
    if not is_valid_identifier(run_id):
        raise HTTPException(status_code=404, detail="Not found")
    return _serve_spa()


def _pdf_support_available() -> bool:
    try:
        import pypdf  # noqa: F401
    except ImportError:
        return False
    return True


def _snapshot_running_research() -> list[dict[str, Any]]:
    """Capture a read-only snapshot of active research runs on the owning event loop."""
    return [r.summary() for r in tuple(_live_runs.values()) if r.status == "running"]


def _read_health_storage() -> tuple[dict[str, Any], int]:
    cache, store = _get_storage()
    return cache.stats(), store.count_runs()


@app.get("/api/health")
async def health() -> dict[str, Any]:
    # Capture active runs on the owning event loop without mutating shared registries.
    running_research = _snapshot_running_research()
    settings = get_settings()
    cache_stats, saved_runs_count = await asyncio.to_thread(_read_health_storage)
    return {
        "status": "ok",
        "today": today_iso(),
        "configured_llm_providers": settings.configured_llm_providers(),
        "tavily_enabled": bool(settings.tavily_api_key.strip()),
        "keyless_connectors": ["duckduckgo", "wikipedia", "arxiv", "hackernews"],
        "pdf_support": _pdf_support_available(),
        "max_sources_cap": settings.evidentia_max_sources,
        "depth_budgets": settings.effective_depth_budgets(),
        "cache_stats": cache_stats,
        "saved_runs_count": saved_runs_count,
        "running_research": running_research,
    }


@app.post("/api/demo/seed")
def seed_demo_run() -> dict[str, Any]:
    """Save the offline demo investigation into SQLite so users can inspect the full GUI immediately."""
    _, store = _get_storage()
    demo = build_demo_report()
    store.save_report(demo)
    return {"run_id": demo.run_id, "report": demo.model_dump()}


@app.post("/api/research")
async def start_research(req: ResearchRequest) -> dict[str, Any]:
    settings = get_settings()
    if not settings.configured_llm_providers():
        raise HTTPException(
            status_code=400,
            detail="No free LLM API key configured in `.env`. Add GEMINI_API_KEY or GROQ_API_KEY (or click 'Open example report').",
        )

    _cleanup_stale_state()
    if _running_research_count() >= _MAX_CONCURRENT_RESEARCH:
        raise HTTPException(
            status_code=429,
            detail=(
                f"{_MAX_CONCURRENT_RESEARCH} research runs are already in progress. "
                "Wait for one to finish (or cancel it) before starting another."
            ),
        )

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    live = LiveRun(run_id, req.topic)
    _live_runs[run_id] = live
    secrets = _configured_secrets(settings)

    def _record_cancelled() -> None:
        if live.is_terminal or live.cancel_controller.is_committed:
            return
        live.request_cancel()
        live.push(
            ProgressEvent(
                run_id=run_id,
                event_type="run_cancelled",
                stage="cancelled",
                message="Research was cancelled. Provider requests already sent may still count toward usage.",
            )
        )
        live.finish("cancelled")

    async def _run_job() -> None:
        async def _push(ev: ProgressEvent) -> None:
            if (live.cancel_requested and not live.cancel_controller.is_committed) or live.is_terminal:
                return
            live.push(ev)

        try:
            if live.cancel_requested or live.cancel_controller.is_cancelled:
                _record_cancelled()
                return
            pipeline = await asyncio.to_thread(ResearchPipeline.from_settings, settings)
            if live.cancel_requested or live.cancel_controller.is_cancelled:
                _record_cancelled()
                return
            with cancellation_scope(live.cancel_controller):
                await pipeline.run(
                    req.topic,
                    depth=req.depth,
                    use_cache=req.use_cache,
                    enable_skeptic=req.enable_skeptic,
                    on_progress=_push,
                    run_id=run_id,
                )
            if live.cancel_controller.is_committed:
                live.finish("completed")
                return
            if live.cancel_requested or live.cancel_controller.is_cancelled:
                _record_cancelled()
                return
            live.finish("completed")
        except asyncio.CancelledError:
            if live.cancel_controller.is_committed:
                live.finish("completed")
            else:
                _record_cancelled()
        except Exception as exc:
            if live.cancel_controller.is_committed:
                live.finish("completed")
                return
            if live.cancel_requested or live.cancel_controller.is_cancelled or live.is_terminal:
                _record_cancelled()
                return
            safe_err = redact_secrets(str(exc), secrets)[:400]
            live.push(
                ProgressEvent(
                    run_id=run_id,
                    event_type="run_error",
                    stage="error",
                    message=safe_err,
                )
            )
            live.finish("failed", safe_err)

    live.task = _spawn_background(_run_job())

    def _on_done(task: asyncio.Task[Any]) -> None:
        # Cancellation before the coroutine first runs skips its except block.
        if task.cancelled():
            _record_cancelled()

    live.task.add_done_callback(_on_done)
    return {"run_id": run_id, "started_at": live.started_at}


@app.get("/api/research/{run_id}/status")
async def research_status(run_id: str) -> dict[str, Any]:
    """Report whether a run is live, finished, failed, or cancelled (works after a page refresh)."""
    if not is_valid_identifier(run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id format")
    _cleanup_stale_state()
    live = _live_runs.get(run_id)
    if live is not None:
        return live.summary()

    def _has_saved_report() -> bool:
        _, store = _get_storage()
        return store.get_report(run_id) is not None

    if await asyncio.to_thread(_has_saved_report):
        return {"run_id": run_id, "status": "completed", "error": None, "event_count": 0}
    raise HTTPException(status_code=404, detail="Research run not found")


@app.post("/api/research/{run_id}/cancel")
async def cancel_research(run_id: str) -> dict[str, str]:
    if not is_valid_identifier(run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id format")
    _cleanup_stale_state()
    live = _live_runs.get(run_id)
    if live is None:
        raise HTTPException(status_code=404, detail="No active research run with this id")
    if live.is_terminal:
        return {"run_id": run_id, "status": live.status}
    if not await live.request_cancel_async():
        if live.cancel_controller.is_committed and not live.is_terminal:
            if not any(ev.get("event_type") == "run_complete" for ev in live.events):
                live.push(
                    ProgressEvent(
                        run_id=run_id,
                        event_type="run_complete",
                        stage="complete",
                        message=f"Research complete ({run_id})",
                        payload={"run_id": run_id},
                    )
                )
            live.finish("completed")
        return {"run_id": run_id, "status": live.status}
    if live.task is None:
        live.push(
            ProgressEvent(
                run_id=run_id,
                event_type="run_cancelled",
                stage="cancelled",
                message="Research was cancelled. Provider requests already sent may still count toward usage.",
            )
        )
        live.finish("cancelled")
        return {"run_id": run_id, "status": "cancelled"}
    live.task.cancel()
    return {"run_id": run_id, "status": "cancelling"}


_MAX_SSE_CURSOR_DIGITS = 20
_MAX_SSE_FROM_INDEX = 1_000_000_000


def _parse_sse_last_event_id(raw_header: str | None) -> int | None:
    """Parse a strictly non-negative ASCII integer SSE `Last-Event-ID`, ignoring malformed values."""
    if not raw_header:
        return None
    raw = raw_header.strip()
    if not raw or len(raw) > _MAX_SSE_CURSOR_DIGITS or not raw.isascii() or not raw.isdigit():
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


@app.get("/api/research/{run_id}/stream")
async def stream_research(
    run_id: str,
    request: Request,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    from_index: int = Query(default=0, ge=0, le=_MAX_SSE_FROM_INDEX, alias="from"),
) -> StreamingResponse:
    """Server-Sent Events stream of live ResearchSteps and conflict alerts.

    Every event carries a 0-based monotonic `id:` so browsers and manual reconnects can
    resume strictly after the last confirmed cursor via `Last-Event-ID` or `?from=<next_idx>`.
    """
    if not is_valid_identifier(run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id format")
    _cleanup_stale_state()
    live = _live_runs.get(run_id)
    if live is None:
        raise HTTPException(status_code=404, detail="No active stream for this run_id")

    start = from_index
    parsed_last_id = _parse_sse_last_event_id(last_event_id)
    if parsed_last_id is not None:
        start = max(start, parsed_last_id + 1)

    async def event_generator() -> AsyncIterator[str]:
        idx = start
        yield "retry: 2500\n\n"
        while True:
            waiter = live.changed  # capture before draining so no notification is missed
            while idx < len(live.events):
                event = live.events[idx]
                yield f"id: {idx}\nevent: {event['event_type']}\ndata: {json.dumps(event)}\n\n"
                idx += 1
            if live.status != "running":
                payload = json.dumps({"status": live.status, "error": live.error})
                yield f"event: end\ndata: {payload}\n\n"
                break
            if await request.is_disconnected():
                break
            try:
                await asyncio.wait_for(waiter.wait(), timeout=_SSE_KEEPALIVE_SECONDS)
            except asyncio.TimeoutError:
                yield ": keep-alive\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/history")
async def list_history(
    limit: int = Query(default=25, ge=1, le=100),
    q: str = Query(default="", max_length=200),
    cursor: str | None = Query(default=None, max_length=512),
) -> dict[str, Any]:
    """Return a bounded, cursor-paginated, optionally filtered page of saved research runs."""
    def _fetch() -> dict[str, Any]:
        _, store = _get_storage()
        return store.list_runs_page(limit=limit, query=q, cursor=cursor)

    try:
        return await asyncio.to_thread(_fetch)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/runs")
async def list_runs(limit: int = Query(default=100, ge=1, le=200)) -> list[dict[str, Any]]:
    def _fetch() -> list[dict[str, Any]]:
        _, store = _get_storage()
        return store.list_runs(limit=limit)

    return await asyncio.to_thread(_fetch)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    if not is_valid_identifier(run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id format")
    _, store = _get_storage()
    report = store.get_report(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Research run not found")
    return report.model_dump()


@app.delete("/api/runs/{run_id}")
async def delete_run(run_id: str) -> dict[str, Any]:
    if not is_valid_identifier(run_id):
        raise HTTPException(status_code=400, detail="Invalid run_id format")
    _cleanup_stale_state()
    live = _live_runs.get(run_id)
    if live is not None and live.status == "running":
        raise HTTPException(status_code=409, detail="This run is still in progress. Cancel it first.")

    def _delete_saved() -> bool:
        _, store = _get_storage()
        return store.delete_run(run_id)

    if not await asyncio.to_thread(_delete_saved):
        raise HTTPException(status_code=404, detail="Research run not found")
    current = _live_runs.get(run_id)
    if current is None or current.status != "running":
        _live_runs.pop(run_id, None)
    return {"run_id": run_id, "deleted": True}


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
        "updated_at": _monotonic(),
    }

    async def _run_eval_job() -> None:
        try:
            pipeline = await asyncio.to_thread(ResearchPipeline.from_settings, settings)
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
                "updated_at": _monotonic(),
            }
        except asyncio.CancelledError:
            _eval_jobs[job_id] = {
                "job_id": job_id,
                "status": "failed",
                "result": None,
                "error": "Evaluation was cancelled.",
                "updated_at": _monotonic(),
            }
        except Exception as exc:
            _eval_jobs[job_id] = {
                "job_id": job_id,
                "status": "failed",
                "result": None,
                "error": redact_secrets(str(exc), secrets)[:400],
                "updated_at": _monotonic(),
            }
        finally:
            _running_eval_ids.discard(job_id)
            _schedule_housekeeping()

    eval_task = _spawn_background(_run_eval_job())

    def _on_eval_done(task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            _running_eval_ids.discard(job_id)
            _eval_jobs[job_id] = {
                "job_id": job_id,
                "status": "failed",
                "result": None,
                "error": "Evaluation was cancelled.",
                "updated_at": _monotonic(),
            }
            _schedule_housekeeping()

    eval_task.add_done_callback(_on_eval_done)
    return {"job_id": job_id, "status": "running"}


@app.get("/api/evals/jobs/{job_id}")
async def get_eval_job(job_id: str) -> dict[str, Any]:
    """Poll status and results of a background evaluation suite run."""
    if not is_valid_identifier(job_id):
        raise HTTPException(status_code=400, detail="Invalid job_id format")
    _cleanup_stale_state()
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
