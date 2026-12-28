import type {
  BenchmarkCase,
  EvalSuiteReport,
  HealthStatus,
  ProgressEvent,
  ResearchReport,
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
  } catch {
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
  getRun: (runId: string) => apiFetch<ResearchReport>(`/api/runs/${encodeURIComponent(runId)}`),
  deleteRun: (runId: string) =>
    apiFetch<{ run_id: string; deleted: boolean }>(`/api/runs/${encodeURIComponent(runId)}`, { method: "DELETE" }),
  startResearch: (payload: { topic: string; depth: Depth; use_cache: boolean; enable_skeptic: boolean }) =>
    apiFetch<{ run_id: string }>("/api/research", { method: "POST", body: JSON.stringify(payload) }),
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
  onEvent: (ev: ProgressEvent) => void;
  onComplete: () => void;
  onError: (msg: string) => void;
  onCancelled: () => void;
  /** The stream is gone (server restarted or run expired); caller should check run status. */
  onLost: () => void;
  onConnectionChange?: (reconnecting: boolean) => void;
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
const MAX_RECONNECT_ATTEMPTS = 8;

/**
 * Subscribe to a run's live events. The server replays the full event log on connect and
 * tags each event with an id, so the browser's built-in EventSource reconnection resumes
 * exactly where it left off after a network blip.
 */
export function subscribeResearchStream(runId: string, handlers: StreamHandlers): () => void {
  const es = new EventSource(`/api/research/${encodeURIComponent(runId)}/stream`);
  let settled = false;
  let failures = 0;

  const settle = (fn: () => void) => {
    if (settled) return;
    settled = true;
    es.close();
    fn();
  };

  const forward = (e: MessageEvent) => {
    if (settled) return;
    failures = 0;
    handlers.onConnectionChange?.(false);
    let parsed: ProgressEvent;
    try {
      parsed = JSON.parse(e.data) as ProgressEvent;
    } catch {
      return;
    }
    handlers.onEvent(parsed);
    if (parsed.event_type === "run_complete") settle(handlers.onComplete);
    else if (parsed.event_type === "run_error") settle(() => handlers.onError(parsed.message));
    else if (parsed.event_type === "run_cancelled") settle(handlers.onCancelled);
  };

  for (const type of STREAM_EVENT_TYPES) es.addEventListener(type, forward as EventListener);

  es.addEventListener("end", (e) => {
    if (settled) return;
    let status = "completed";
    let error: string | null = null;
    try {
      const data = JSON.parse((e as MessageEvent).data || "{}");
      status = data.status || status;
      error = data.error || null;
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
