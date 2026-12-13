import type {
  BenchmarkCase,
  EvalSuiteReport,
  HealthStatus,
  ProgressEvent,
  ResearchReport,
  RunSummary,
} from "../types";

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      msg = data.detail || msg;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => apiFetch<HealthStatus>("/api/health"),
  seedDemo: () => apiFetch<{ run_id: string; report: ResearchReport }>("/api/demo/seed", { method: "POST" }),
  listRuns: () => apiFetch<RunSummary[]>("/api/runs"),
  getRun: (runId: string) => apiFetch<ResearchReport>(`/api/runs/${encodeURIComponent(runId)}`),
  startResearch: (payload: {
    topic: string;
    depth: "quick" | "standard" | "deep";
    use_cache: boolean;
    enable_skeptic: boolean;
  }) =>
    apiFetch<{ run_id: string }>("/api/research", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getBenchmarks: () => apiFetch<BenchmarkCase[]>("/api/benchmarks"),
  listEvals: () => apiFetch<EvalSuiteReport[]>("/api/evals"),
  runEvals: (payload: { limit: number; depth: "quick" | "standard"; use_cache: boolean }) =>
    apiFetch<{ job_id: string; status: string }>("/api/evals/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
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

export function subscribeResearchStream(
  runId: string,
  handlers: {
    onEvent: (ev: ProgressEvent) => void;
    onComplete: () => void;
    onError: (msg: string) => void;
  }
): () => void {
  const es = new EventSource(`/api/research/${encodeURIComponent(runId)}/stream`);
  let settled = false;

  const finishOk = () => {
    if (settled) return;
    settled = true;
    es.close();
    handlers.onComplete();
  };

  const finishErr = (msg: string) => {
    if (settled) return;
    settled = true;
    es.close();
    handlers.onError(msg);
  };

  const forward = (e: MessageEvent) => {
    try {
      const parsed = JSON.parse(e.data) as ProgressEvent;
      handlers.onEvent(parsed);
      if (parsed.event_type === "run_complete") {
        finishOk();
      } else if (parsed.event_type === "run_error") {
        finishErr(parsed.message);
      }
    } catch {
      // ignore keep-alives
    }
  };

  for (const type of ["stage_start", "step_logged", "conflict_found", "run_complete", "run_error"]) {
    es.addEventListener(type, forward as EventListener);
  }
  es.addEventListener("end", () => {
    finishOk();
  });
  es.onerror = () => {
    finishErr("Lost live connection to research stream.");
  };

  return () => {
    settled = true;
    es.close();
  };
}
