import type { ProgressCounters, ProgressEvent, ResearchStep, RunStatusInfo } from "../types";
import type { StreamHandlers, StreamSubscribeOptions } from "./api";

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
  lastEventId: number | null;
}

export const EMPTY_PROGRESS_COUNTERS: ProgressCounters = {
  searches: 0,
  sources: 0,
  claims: 0,
  conflicts: 0,
};

const TERMINAL_STAGES = new Set(["complete", "error", "cancelled"]);
const TERMINAL_PHASES = new Set(["completed", "failed", "cancelled"]);

export const DEFAULT_RECONNECT_BASE_DELAY_MS = 750;
export const MAX_RECONNECT_DELAY_MS = 4000;

export function computeReconnectDelayMs(
  attempt: number,
  baseDelayMs = DEFAULT_RECONNECT_BASE_DELAY_MS
): number {
  const safeBase =
    Number.isFinite(baseDelayMs) && baseDelayMs >= 0 ? baseDelayMs : DEFAULT_RECONNECT_BASE_DELAY_MS;
  if (safeBase === 0) return 0;
  const exponent = Math.max(0, Math.floor(attempt) - 1);
  return Math.min(MAX_RECONNECT_DELAY_MS, Math.round(safeBase * 2 ** exponent));
}

function isNotFoundError(err: unknown): boolean {
  return (
    typeof err === "object" &&
    err !== null &&
    "status" in err &&
    (err as { status?: unknown }).status === 404
  );
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    globalThis.setTimeout(resolve, ms);
  });
}

function parseNonNegativeInt(value: unknown): number | null {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return null;
  return Math.floor(value);
}

/**
 * Convert an authoritative server `started_at` timestamp (documented Unix epoch seconds)
 * into JavaScript epoch milliseconds for elapsed duration timers.
 */
export function parseEpochSecondsToMs(value: unknown): number | null {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return null;
  return Math.round(value * 1000);
}

/** Compute the next 0-based SSE cursor (`?from=<n>`) from the highest confirmed event ID. */
export function nextResumeCursor(lastEventId: number | null): number {
  if (typeof lastEventId === "number" && Number.isSafeInteger(lastEventId) && lastEventId >= 0) {
    return lastEventId + 1;
  }
  return 0;
}

export function isTerminalLivePhase(phase: unknown): boolean {
  return typeof phase === "string" && TERMINAL_PHASES.has(phase);
}

export function getRetryActionForPhase(phase: unknown): "reload_report" | "restart_research" {
  return phase === "completed" ? "reload_report" : "restart_research";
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
    lastEventId: null,
  };
}

/**
 * Pure reducer applying one typed ProgressEvent to live run progress state.
 *
 * - Ignores events once the live run has reached a terminal phase (`completed` | `failed` | `cancelled`).
 * - Enforces monotonic SSE event cursors so duplicate/reordered stale events never rewind state.
 * - Never parses display strings (`output_summary` / `input_summary`) for counters.
 * - Replaces the active conflict list atomically on `conflicts_updated` (including empty `[]`).
 */
export function applyProgressEvent<T extends LiveProgressState & { phase?: string }>(
  prev: T,
  ev: ProgressEvent,
  eventId?: number | null
): T {
  if (isTerminalLivePhase(prev.phase)) {
    return prev;
  }

  const incomingId =
    typeof eventId === "number" && Number.isSafeInteger(eventId) && eventId >= 0 ? eventId : null;
  if (incomingId !== null && prev.lastEventId !== null && incomingId <= prev.lastEventId) {
    return prev;
  }

  const next: T = { ...prev };
  if (incomingId !== null) {
    next.lastEventId = incomingId;
  }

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
      const parsedTs = new Date(ev.step.timestamp).getTime();
      if (Number.isFinite(parsedTs)) {
        next.startedAt = parsedTs - Math.max(0, ev.step.duration_ms);
      }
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

export interface ResumableStreamDeps {
  runId: string;
  isCurrent: () => boolean;
  subscribe: (
    runId: string,
    handlers: StreamHandlers,
    options?: StreamSubscribeOptions
  ) => () => void;
  fetchStatus: (runId: string) => Promise<RunStatusInfo>;
  onEvent: (ev: ProgressEvent, eventId: number | null) => void;
  onComplete: () => Promise<void> | void;
  onError: (msg: string) => void;
  onCancelled: () => void;
  onLost: () => void;
  onConnectionChange: (reconnecting: boolean) => void;
  onStartedAt?: (startedAtMs: number) => void;
  initialFromIndex?: number;
  maxManualReconnects?: number;
  reconnectBaseDelayMs?: number;
  sleep?: (ms: number) => Promise<void>;
}

/**
 * Manages a live run SSE subscription with monotonic cursor resumption, bounded manual
 * reconnects with exponential backoff on transient disconnects or status-check failures,
 * generation guarding, and immutable terminal settlement.
 */
export function connectResumableRunStream(deps: ResumableStreamDeps): () => void {
  const maxManualReconnects = Math.max(1, deps.maxManualReconnects ?? 3);
  const baseDelayMs = deps.reconnectBaseDelayMs ?? DEFAULT_RECONNECT_BASE_DELAY_MS;
  const sleep = deps.sleep ?? defaultSleep;
  const initialFrom =
    typeof deps.initialFromIndex === "number" &&
    Number.isSafeInteger(deps.initialFromIndex) &&
    deps.initialFromIndex > 0
      ? deps.initialFromIndex
      : 0;

  let activeCleanup: (() => void) | null = null;
  let closed = false;
  let settled = false;
  let recovering = false;
  let lastConfirmedId = initialFrom > 0 ? initialFrom - 1 : -1;
  let manualReconnectsWithoutProgress = 0;

  const isActive = () => !closed && !settled && deps.isCurrent();

  const finish = (fn: () => void) => {
    if (!isActive()) return;
    settled = true;
    const cleanup = activeCleanup;
    activeCleanup = null;
    cleanup?.();
    fn();
  };

  const openFrom = (fromIndex: number) => {
    if (!isActive()) return;
    const prevCleanup = activeCleanup;
    activeCleanup = null;
    prevCleanup?.();

    const connectionCleanup = deps.subscribe(
      deps.runId,
      {
        onEvent: (ev, eventId) => {
          if (!isActive()) return;
          const validId =
            typeof eventId === "number" && Number.isSafeInteger(eventId) && eventId >= 0
              ? eventId
              : null;
          if (validId !== null) {
            if (validId <= lastConfirmedId) return;
            lastConfirmedId = validId;
          }
          manualReconnectsWithoutProgress = 0;
          deps.onEvent(ev, validId);
        },
        onComplete: () => finish(() => void deps.onComplete()),
        onError: (msg) => finish(() => deps.onError(msg)),
        onCancelled: () => finish(() => deps.onCancelled()),
        onConnectionChange: (reconnecting) => {
          if (isActive()) deps.onConnectionChange(reconnecting);
        },
        onLost: async () => {
          if (!isActive() || recovering) return;
          recovering = true;
          let retriedStatusInThisCycle = false;
          try {
            deps.onConnectionChange(true);
            while (isActive()) {
              let status: RunStatusInfo;
              try {
                status = await deps.fetchStatus(deps.runId);
              } catch (err) {
                if (!isActive()) return;
                if (isNotFoundError(err) || manualReconnectsWithoutProgress >= maxManualReconnects) {
                  finish(() => deps.onLost());
                  return;
                }
                manualReconnectsWithoutProgress += 1;
                retriedStatusInThisCycle = true;
                deps.onConnectionChange(true);
                await sleep(computeReconnectDelayMs(manualReconnectsWithoutProgress, baseDelayMs));
                continue;
              }
              if (!isActive()) return;
              const startedAtMs = parseEpochSecondsToMs(status.started_at);
              if (startedAtMs !== null) {
                deps.onStartedAt?.(startedAtMs);
              }
              if (status.status === "running") {
                if (retriedStatusInThisCycle) {
                  openFrom(lastConfirmedId + 1);
                  return;
                }
                if (manualReconnectsWithoutProgress < maxManualReconnects) {
                  manualReconnectsWithoutProgress += 1;
                  if (manualReconnectsWithoutProgress > 1) {
                    deps.onConnectionChange(true);
                    await sleep(computeReconnectDelayMs(manualReconnectsWithoutProgress, baseDelayMs));
                    if (!isActive()) return;
                  }
                  openFrom(lastConfirmedId + 1);
                  return;
                }
                finish(() => deps.onLost());
                return;
              }
              if (status.status === "completed") {
                finish(() => void deps.onComplete());
                return;
              }
              if (status.status === "cancelled") {
                finish(() => deps.onCancelled());
                return;
              }
              if (status.status === "failed") {
                finish(() => deps.onError(status.error || "Research failed."));
                return;
              }
              finish(() => deps.onLost());
              return;
            }
          } finally {
            recovering = false;
          }
        },
      },
      { fromIndex }
    );

    if (closed || settled) {
      connectionCleanup();
    } else {
      activeCleanup = connectionCleanup;
    }
  };

  openFrom(initialFrom);

  return () => {
    closed = true;
    const cleanup = activeCleanup;
    activeCleanup = null;
    cleanup?.();
  };
}
