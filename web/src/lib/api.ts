import type {
  BenchmarkCase,
  EvalSuiteReport,
  HealthStatus,
  ProgressEvent,
  ResearchReport,
  RunHistoryPage,
  RunStatusInfo,
  RunSummary,
} from "../types";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

const NETWORK_ERROR =
  "Can't reach the Evidentia server. Make sure `evidentia serve` is running, then try again.";

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    });
  } catch (err) {
    if (
      typeof err === "object" &&
      err !== null &&
      "name" in err &&
      (err as { name?: unknown }).name === "AbortError"
    ) {
      throw err;
    }
    throw new ApiError(NETWORK_ERROR, 0);
  }
  if (!res.ok) {
    let msg = `Request failed (HTTP ${res.status})`;
    try {
      const data = await res.json();
      if (typeof data.detail === "string") msg = data.detail;
      else if (Array.isArray(data.detail) && data.detail[0]?.msg) msg = String(data.detail[0].msg);
    } catch {
      // keep default message
    }
    throw new ApiError(msg, res.status);
  }
  return res.json() as Promise<T>;
}

export type Depth = "quick" | "standard" | "deep";

export const api = {
  health: () => apiFetch<HealthStatus>("/api/health"),
  seedDemo: () => apiFetch<{ run_id: string; report: ResearchReport }>("/api/demo/seed", { method: "POST" }),
  listRuns: (limit = 200) => apiFetch<RunSummary[]>(`/api/runs?limit=${limit}`),
  listHistory: (
    params?: { limit?: number; q?: string; cursor?: string | null },
    signal?: AbortSignal
  ) => {
    const qs = new URLSearchParams();
    if (typeof params?.limit === "number") qs.set("limit", String(params.limit));
    const trimmed = params?.q?.trim();
    if (trimmed) qs.set("q", trimmed);
    if (params?.cursor) qs.set("cursor", params.cursor);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<RunHistoryPage>(`/api/history${suffix}`, signal ? { signal } : undefined);
  },
  getRun: (runId: string) => apiFetch<ResearchReport>(`/api/runs/${encodeURIComponent(runId)}`),
  deleteRun: (runId: string) =>
    apiFetch<{ run_id: string; deleted: boolean }>(`/api/runs/${encodeURIComponent(runId)}`, { method: "DELETE" }),
  startResearch: (payload: { topic: string; depth: Depth; use_cache: boolean; enable_skeptic: boolean }) =>
    apiFetch<{ run_id: string; started_at?: number }>("/api/research", { method: "POST", body: JSON.stringify(payload) }),
  researchStatus: (runId: string) =>
    apiFetch<RunStatusInfo>(`/api/research/${encodeURIComponent(runId)}/status`),
  cancelResearch: (runId: string) =>
    apiFetch<{ run_id: string; status: string }>(`/api/research/${encodeURIComponent(runId)}/cancel`, {
      method: "POST",
    }),
  getBenchmarks: () => apiFetch<BenchmarkCase[]>("/api/benchmarks"),
  listEvals: () => apiFetch<EvalSuiteReport[]>("/api/evals"),
  runEvals: (payload: { limit: number; depth: "quick" | "standard"; use_cache: boolean }) =>
    apiFetch<{ job_id: string; status: string }>("/api/evals/run", { method: "POST", body: JSON.stringify(payload) }),
  getEvalJob: (jobId: string) =>
    apiFetch<{
      job_id: string;
      status: "running" | "completed" | "failed";
      result: EvalSuiteReport | null;
      error: string | null;
    }>(`/api/evals/jobs/${encodeURIComponent(jobId)}`),
  clearCache: (expiredOnly = false) =>
    apiFetch<{ deleted_search_entries: number; deleted_page_entries: number }>(
      `/api/cache/clear?expired_only=${expiredOnly}`,
      { method: "POST" }
    ),
};

export interface StreamHandlers {
  onEvent: (ev: ProgressEvent, eventId?: number | null) => void;
  onComplete: () => void;
  onError: (msg: string) => void;
  onCancelled: () => void;
  /** The stream is gone (server restarted or run expired); caller should check run status. */
  onLost: () => void;
  onConnectionChange?: (reconnecting: boolean) => void;
}

export interface StreamSubscribeOptions {
  /** Zero-based event index to resume from (`?from=<index>`). */
  fromIndex?: number;
}

const STREAM_EVENT_TYPES = [
  "stage_start",
  "step_logged",
  "conflict_found",
  "conflicts_updated",
  "run_complete",
  "run_error",
  "run_cancelled",
];
const STREAM_EVENT_TYPE_SET = new Set(STREAM_EVENT_TYPES);
const MAX_RECONNECT_ATTEMPTS = 8;
const SSE_EVENT_ID_RE = /^\d{1,20}$/;

/** Parse a strictly non-negative ASCII integer SSE `lastEventId`, returning `null` if invalid. */
export function parseSseEventId(raw: unknown): number | null {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!SSE_EVENT_ID_RE.test(trimmed)) return null;
  const parsed = Number(trimmed);
  return Number.isSafeInteger(parsed) && parsed >= 0 ? parsed : null;
}

/**
 * Validate a parsed SSE JSON payload before accepting it or advancing the monotonic cursor.
 *
 * - Rejects non-object payloads (`null`, primitives, arrays) and missing/unknown `event_type`.
 * - Rejects mismatched `run_id`; when a frame carries a cursor (`hasCursor`), a matching `run_id`
 *   plus string `stage` and `message` are required so malformed or cross-run frames never advance
 *   the cursor and cause valid events to be skipped.
 */
export function parseValidProgressEvent(
  raw: unknown,
  expectedRunId: string,
  options?: { hasCursor?: boolean; expectedEventType?: string }
): ProgressEvent | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return null;
  }
  const obj = raw as Record<string, unknown>;
  if (typeof obj.event_type !== "string" || !STREAM_EVENT_TYPE_SET.has(obj.event_type)) {
    return null;
  }
  if (options?.expectedEventType && obj.event_type !== options.expectedEventType) {
    return null;
  }
  const hasCursor = Boolean(options?.hasCursor);
  if (obj.run_id !== undefined) {
    if (typeof obj.run_id !== "string" || obj.run_id !== expectedRunId) {
      return null;
    }
  } else if (hasCursor) {
    return null;
  }
  if (obj.stage !== undefined) {
    if (typeof obj.stage !== "string") return null;
  } else if (hasCursor) {
    return null;
  }
  if (obj.message !== undefined) {
    if (typeof obj.message !== "string") return null;
  } else if (hasCursor) {
    return null;
  }
  if (obj.timestamp !== undefined && typeof obj.timestamp !== "string") {
    return null;
  }
  if (
    obj.payload !== undefined &&
    obj.payload !== null &&
    (typeof obj.payload !== "object" || Array.isArray(obj.payload))
  ) {
    return null;
  }
  if (
    obj.step !== undefined &&
    obj.step !== null &&
    (typeof obj.step !== "object" || Array.isArray(obj.step))
  ) {
    return null;
  }
  return obj as unknown as ProgressEvent;
}

/**
 * Subscribe to a run's live events. The server tags every event with a 0-based monotonic `id:`,
 * so automatic reconnects (`Last-Event-ID`) and manual reconnects (`?from=<next>`) resume strictly
 * after the last confirmed cursor without replaying or rewinding state on duplicate/stale events.
 */
export function subscribeResearchStream(
  runId: string,
  handlers: StreamHandlers,
  options?: StreamSubscribeOptions
): () => void {
  const initialFrom =
    typeof options?.fromIndex === "number" && Number.isSafeInteger(options.fromIndex) && options.fromIndex > 0
      ? options.fromIndex
      : 0;
  const baseUrl = `/api/research/${encodeURIComponent(runId)}/stream`;
  const url = initialFrom > 0 ? `${baseUrl}?from=${initialFrom}` : baseUrl;
  const es = new EventSource(url);
  let settled = false;
  let failures = 0;
  let lastConfirmedId = initialFrom > 0 ? initialFrom - 1 : -1;

  const settle = (fn: () => void) => {
    if (settled) return;
    settled = true;
    es.close();
    fn();
  };

  const forward = (expectedEventType: string) => (e: MessageEvent) => {
    if (settled) return;
    const eventId = parseSseEventId(e.lastEventId);
    if (eventId !== null && eventId <= lastConfirmedId) {
      return;
    }
    let rawParsed: unknown;
    try {
      rawParsed = JSON.parse(e.data);
    } catch {
      return;
    }
    const parsed = parseValidProgressEvent(rawParsed, runId, {
      hasCursor: eventId !== null,
      expectedEventType,
    });
    if (!parsed) {
      return;
    }
    failures = 0;
    handlers.onConnectionChange?.(false);
    if (eventId !== null) {
      lastConfirmedId = eventId;
    }
    handlers.onEvent(parsed, eventId);
    if (parsed.event_type === "run_complete") settle(handlers.onComplete);
    else if (parsed.event_type === "run_error") settle(() => handlers.onError(parsed.message || "Research failed."));
    else if (parsed.event_type === "run_cancelled") settle(handlers.onCancelled);
  };

  for (const type of STREAM_EVENT_TYPES) es.addEventListener(type, forward(type) as EventListener);

  es.addEventListener("end", (e) => {
    if (settled) return;
    let status = "completed";
    let error: string | null = null;
    try {
      const data = JSON.parse((e as MessageEvent).data || "{}");
      if (data && typeof data === "object" && !Array.isArray(data)) {
        if (typeof data.run_id === "string" && data.run_id !== runId) {
          return;
        }
        if (typeof data.status === "string" && data.status) status = data.status;
        if (typeof data.error === "string" && data.error) error = data.error;
      }
    } catch {
      // default to completed
    }
    if (status === "failed") settle(() => handlers.onError(error || "Research failed."));
    else if (status === "cancelled") settle(handlers.onCancelled);
    else settle(handlers.onComplete);
  });

  es.onopen = () => {
    if (settled) return;
    failures = 0;
    handlers.onConnectionChange?.(false);
  };

  es.onerror = () => {
    if (settled) return;
    if (es.readyState === EventSource.CLOSED) {
      settle(handlers.onLost);
      return;
    }
    failures += 1;
    handlers.onConnectionChange?.(true);
    if (failures >= MAX_RECONNECT_ATTEMPTS) settle(handlers.onLost);
  };

  return () => {
    settled = true;
    es.close();
  };
}
