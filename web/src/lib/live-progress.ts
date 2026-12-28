import type { ProgressCounters, ProgressEvent, ResearchStep } from "../types";

export interface LiveConflict {
  conflict_id: string;
  topic: string;
  conflict_type: string;
  resolved: boolean;
}

export interface LiveProgressState {
  stage: string | null;
  visitedStages: string[];
  message: string;
  steps: ResearchStep[];
  conflicts: LiveConflict[];
  counters: ProgressCounters;
  startedAt: number | null;
}

export const EMPTY_PROGRESS_COUNTERS: ProgressCounters = {
  searches: 0,
  sources: 0,
  claims: 0,
  conflicts: 0,
};

const TERMINAL_STAGES = new Set(["complete", "error", "cancelled"]);

function parseNonNegativeInt(value: unknown): number | null {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return null;
  return Math.floor(value);
}

export function parseProgressCounters(raw: unknown): ProgressCounters | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;
  const searches = parseNonNegativeInt(obj.searches);
  const sources = parseNonNegativeInt(obj.sources);
  const claims = parseNonNegativeInt(obj.claims);
  const conflicts = parseNonNegativeInt(obj.conflicts);
  if (searches === null || sources === null || claims === null || conflicts === null) return null;
  return { searches, sources, claims, conflicts };
}

export function parseLiveConflict(raw: unknown): LiveConflict | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;
  if (typeof obj.conflict_id !== "string" || !obj.conflict_id.trim()) return null;
  return {
    conflict_id: obj.conflict_id,
    topic: typeof obj.topic === "string" ? obj.topic : "",
    conflict_type: typeof obj.conflict_type === "string" ? obj.conflict_type : "unresolved_debate",
    resolved: Boolean(obj.resolved),
  };
}

export function createInitialLiveProgress(startedAt: number | null = null): LiveProgressState {
  return {
    stage: "planner",
    visitedStages: ["planner"],
    message: "",
    steps: [],
    conflicts: [],
    counters: { ...EMPTY_PROGRESS_COUNTERS },
    startedAt,
  };
}

/**
 * Pure reducer applying one typed ProgressEvent to live run progress state.
 *
 * - Never parses display strings (`output_summary` / `input_summary`) for counters.
 * - Replaces the active conflict list atomically on `conflicts_updated` (including empty `[]`).
 */
export function applyProgressEvent<T extends LiveProgressState>(prev: T, ev: ProgressEvent): T {
  const next: T = { ...prev };

  if (ev.stage && !TERMINAL_STAGES.has(ev.stage)) {
    next.stage = ev.stage;
    if (!prev.visitedStages.includes(ev.stage)) {
      next.visitedStages = [...prev.visitedStages, ev.stage];
    }
  }

  if (ev.message) {
    next.message = ev.message;
  }

  if (ev.event_type === "step_logged" && ev.step) {
    if (!prev.steps.some((s) => s.step_index === ev.step!.step_index)) {
      next.steps = [...prev.steps, ev.step];
    }
    if (next.startedAt === null) {
      next.startedAt = new Date(ev.step.timestamp).getTime() - ev.step.duration_ms;
    }
  }

  if (ev.event_type === "conflicts_updated" && ev.payload && Array.isArray(ev.payload.conflicts)) {
    const seenIds = new Set<string>();
    const snapshot: LiveConflict[] = [];
    for (const item of ev.payload.conflicts) {
      const parsed = parseLiveConflict(item);
      if (parsed && !seenIds.has(parsed.conflict_id)) {
        seenIds.add(parsed.conflict_id);
        snapshot.push(parsed);
      }
    }
    next.conflicts = snapshot;
  } else if (ev.event_type === "conflict_found" && ev.payload) {
    const parsed = parseLiveConflict(ev.payload);
    if (parsed) {
      next.conflicts = [...prev.conflicts.filter((c) => c.conflict_id !== parsed.conflict_id), parsed];
    }
  }

  const typedCounters = parseProgressCounters(ev.counters);
  if (typedCounters) {
    next.counters =
      ev.event_type === "conflicts_updated" || ev.event_type === "conflict_found"
        ? { ...typedCounters, conflicts: next.conflicts.length }
        : typedCounters;
  } else if (ev.event_type === "conflicts_updated" || ev.event_type === "conflict_found") {
    next.counters = { ...next.counters, conflicts: next.conflicts.length };
  }

  return next;
}
