import { useCallback, useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, RotateCcw, Search, Trash2, X } from "lucide-react";
import { ApiError } from "../lib/api";
import { evidenceFromSummary } from "../lib/evidence";
import {
  applyHistoryPageError,
  applyHistoryPageResponse,
  beginHistoryQuery,
  beginNextHistoryPage,
  beginPrevHistoryPage,
  createInitialHistoryState,
  formatHistoryRange,
  HISTORY_PAGE_SIZE,
  planReloadAfterDelete,
  type HistoryState,
} from "../lib/history";
import { depthLabel, formatDateShort, formatRelative, pluralize } from "../lib/labels";
import { linkProps, runPath } from "../lib/router";
import type { RunHistoryPage } from "../types";
import { Badge, Button, EmptyState } from "./ui";

interface HistoryViewProps {
  fetchHistory: (
    params: { limit: number; q?: string; cursor?: string | null },
    signal?: AbortSignal
  ) => Promise<RunHistoryPage>;
  onDelete: (runId: string) => Promise<void>;
  onLoadDemo: () => void;
  refreshToken?: number;
  pageSize?: number;
}

const SEARCH_DEBOUNCE_MS = 200;

function isAbortError(err: unknown): boolean {
  return (
    typeof err === "object" &&
    err !== null &&
    "name" in err &&
    (err as { name?: unknown }).name === "AbortError"
  );
}

export function HistoryView({
  fetchHistory,
  onDelete,
  onLoadDemo,
  refreshToken = 0,
  pageSize = HISTORY_PAGE_SIZE,
}: HistoryViewProps) {
  const [queryInput, setQueryInput] = useState("");
  const [state, setState] = useState<HistoryState>(createInitialHistoryState);
  const [confirming, setConfirming] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);

  const stateRef = useRef<HistoryState>(state);
  stateRef.current = state;
  const requestGenRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const debounceRef = useRef<number | null>(null);
  const lastRefreshTokenRef = useRef(refreshToken);

  const runFetch = useCallback(
    async (query: string, cursor: string | null) => {
      const gen = ++requestGenRef.current;
      abortRef.current?.abort();
      const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
      abortRef.current = controller;

      try {
        const page = await fetchHistory(
          { limit: pageSize, q: query, cursor },
          controller?.signal
        );
        if (gen !== requestGenRef.current) return;
        // If trailing rows on a later page were deleted elsewhere, fall back to page 1 cleanly.
        if (page.items.length === 0 && page.matching_count > 0 && stateRef.current.pageIndex > 0) {
          const resetPlan = beginHistoryQuery(stateRef.current, query);
          setState(resetPlan.state);
          void runFetch(resetPlan.query, null);
          return;
        }
        setState((prev) => applyHistoryPageResponse(prev, page));
      } catch (err) {
        if (gen !== requestGenRef.current || isAbortError(err)) return;
        // If a stored cursor was rejected as invalid, fall back cleanly to page 1.
        if (cursor !== null && err instanceof ApiError && err.status === 400) {
          const resetPlan = beginHistoryQuery(stateRef.current, query);
          setState(resetPlan.state);
          void runFetch(resetPlan.query, null);
          return;
        }
        setState((prev) =>
          applyHistoryPageError(
            prev,
            err instanceof Error ? err.message : "Could not load saved reports."
          )
        );
      }
    },
    [fetchHistory, pageSize]
  );

  // Initial load on mount
  useEffect(() => {
    void runFetch("", null);
    return () => {
      requestGenRef.current += 1;
      abortRef.current?.abort();
      if (debounceRef.current !== null) {
        window.clearTimeout(debounceRef.current);
      }
    };
  }, [runFetch]);

  // Reload current page when external app state signals a new or removed report
  useEffect(() => {
    if (refreshToken === lastRefreshTokenRef.current) return;
    lastRefreshTokenRef.current = refreshToken;
    const current = stateRef.current;
    const cursor = current.cursorStack[current.pageIndex] ?? null;
    setState((prev) => ({ ...prev, loading: true, error: null }));
    void runFetch(current.appliedQuery, cursor);
  }, [refreshToken, runFetch]);

  const applySearch = useCallback(
    (rawQuery: string) => {
      if (debounceRef.current !== null) {
        window.clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
      const plan = beginHistoryQuery(stateRef.current, rawQuery);
      setConfirming(null);
      setState(plan.state);
      void runFetch(plan.query, plan.cursor);
    },
    [runFetch]
  );

  const handleQueryChange = (nextValue: string) => {
    setQueryInput(nextValue);
    if (debounceRef.current !== null) {
      window.clearTimeout(debounceRef.current);
    }
    debounceRef.current = window.setTimeout(() => {
      debounceRef.current = null;
      if (nextValue.trim() !== stateRef.current.appliedQuery) {
        applySearch(nextValue);
      }
    }, SEARCH_DEBOUNCE_MS);
  };

  const handleNextPage = () => {
    const plan = beginNextHistoryPage(stateRef.current);
    if (!plan) return;
    setConfirming(null);
    setState(plan.state);
    void runFetch(plan.query, plan.cursor);
    if (typeof window !== "undefined") window.scrollTo({ top: 0 });
  };

  const handlePrevPage = () => {
    const plan = beginPrevHistoryPage(stateRef.current);
    if (!plan) return;
    setConfirming(null);
    setState(plan.state);
    void runFetch(plan.query, plan.cursor);
    if (typeof window !== "undefined") window.scrollTo({ top: 0 });
  };

  const handleRetry = () => {
    const current = stateRef.current;
    const cursor = current.cursorStack[current.pageIndex] ?? null;
    setState((prev) => ({ ...prev, loading: true, error: null }));
    void runFetch(current.appliedQuery, cursor);
  };

  const handleDelete = async (runId: string) => {
    setDeleting(runId);
    try {
      await onDelete(runId);
      const plan = planReloadAfterDelete(stateRef.current, runId);
      setState(plan.state);
      void runFetch(plan.query, plan.cursor);
    } catch {
      // App already surfaced the error banner; keep the row intact.
    } finally {
      setDeleting(null);
      setConfirming(null);
    }
  };

  const showSearchBox = state.totalCount > 0 || queryInput.length > 0 || state.appliedQuery.length > 0;
  const { start, end, totalPages } = formatHistoryRange(state, pageSize);
  const showPagination = state.matchingCount > 0 && (state.pageIndex > 0 || state.hasMore);

  const subtitle = !state.initialized && state.loading
    ? "Loading saved reports…"
    : state.totalCount === 0
    ? "Reports you run are saved here."
    : state.appliedQuery
    ? `${pluralize(state.matchingCount, "matching report")} out of ${pluralize(state.totalCount, "saved report")}.`
    : `${pluralize(state.totalCount, "saved report")}. Opening one works offline and makes no new searches.`;

  return (
    <section className="anim-view max-w-4xl mx-auto px-5 py-8 space-y-5" aria-labelledby="history-title">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 id="history-title" className="text-2xl font-bold tracking-tight">
            History
          </h1>
          <p className="text-sm mt-1" style={{ color: "var(--text-muted)" }}>
            {subtitle}
          </p>
        </div>
        {showSearchBox && (
          <form
            role="search"
            className="relative w-full sm:w-80"
            onSubmit={(e) => {
              e.preventDefault();
              applySearch(queryInput);
            }}
          >
            <label className="relative block">
              <span className="sr-only">Search reports</span>
              <Search
                size={16}
                className="absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
                style={{ color: "var(--text-subtle)" }}
                aria-hidden="true"
              />
              <input
                type="search"
                value={queryInput}
                onChange={(e) => handleQueryChange(e.target.value)}
                placeholder="Search all saved reports"
                maxLength={200}
                className="w-full min-h-[44px] pl-9 pr-9 rounded-lg border text-sm outline-none"
                style={{ background: "var(--surface)", borderColor: "var(--border-strong)", color: "var(--text)" }}
              />
            </label>
            {queryInput && (
              <button
                type="button"
                aria-label="Clear search"
                onClick={() => {
                  setQueryInput("");
                  applySearch("");
                }}
                className="absolute right-1.5 top-1/2 -translate-y-1/2 w-8 h-8 inline-flex items-center justify-center rounded-md btn-press"
                style={{ color: "var(--text-subtle)" }}
              >
                <X size={15} aria-hidden="true" />
              </button>
            )}
          </form>
        )}
      </div>

      {state.error ? (
        <EmptyState
          title="Could not load history"
          action={
            <Button variant="primary" icon={<RotateCcw size={15} aria-hidden="true" />} onClick={handleRetry}>
              Try again
            </Button>
          }
        >
          {state.error}
        </EmptyState>
      ) : state.loading && state.items.length === 0 ? (
        <div className="space-y-3" aria-busy="true" aria-label="Loading saved reports">
          {[0, 1, 2].map((i) => (
            <div key={i} className="h-[74px] rounded-xl skel-shimmer" />
          ))}
        </div>
      ) : state.totalCount === 0 && !state.appliedQuery ? (
        <EmptyState
          title="No saved reports yet"
          action={
            <Button variant="primary" onClick={onLoadDemo}>
              Open the example report
            </Button>
          }
        >
          Run your first question from the Research page, or explore the example to see how reports work.
        </EmptyState>
      ) : state.items.length === 0 ? (
        <EmptyState
          title="No matching reports"
          action={
            state.appliedQuery ? (
              <Button
                onClick={() => {
                  setQueryInput("");
                  applySearch("");
                }}
              >
                Clear search
              </Button>
            ) : undefined
          }
        >
          Nothing in your history matches “{state.appliedQuery}”.
        </EmptyState>
      ) : (
        <>
          <ul
            className="space-y-3"
            aria-busy={state.loading || undefined}
            style={{ opacity: state.loading ? 0.65 : 1, transition: "opacity 150ms ease" }}
          >
            {state.items.map((run, idx) => {
              const ev = evidenceFromSummary(run.overall_consensus, run.sources_count);
              const isConfirming = confirming === run.run_id;
              return (
                <li
                  key={run.run_id}
                  className="anim-item rounded-xl border flex items-stretch overflow-hidden card-lift-target"
                  style={{ background: "var(--surface)", borderColor: "var(--border)", animationDelay: `${Math.min(200, idx * 30)}ms` }}
                >
                  <a {...linkProps(runPath(run.run_id))} className="flex-1 min-w-0 p-4 block" style={{ color: "var(--text)" }}>
                    <span className="block text-base font-semibold leading-snug">{run.topic}</span>
                    <span className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs tabular-nums" style={{ color: "var(--text-muted)" }}>
                      <Badge tone={ev.tone}>{ev.label}</Badge>
                      <span>{pluralize(run.sources_count, "source")}</span>
                      {run.conflicts_count > 0 && <span>{pluralize(run.conflicts_count, "disagreement")}</span>}
                      <span>{depthLabel(run.depth)}</span>
                      <span title={formatDateShort(run.created_at)}>{formatRelative(run.created_at)}</span>
                    </span>
                  </a>
                  <div className="flex items-center gap-1.5 pr-3 shrink-0">
                    {isConfirming ? (
                      <>
                        <Button
                          size="sm"
                          variant="danger"
                          loading={deleting === run.run_id}
                          onClick={() => void handleDelete(run.run_id)}
                        >
                          Delete
                        </Button>
                        <Button size="sm" variant="ghost" onClick={() => setConfirming(null)}>
                          Keep
                        </Button>
                      </>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirming(run.run_id)}
                        aria-label={`Delete report: ${run.topic}`}
                        className="w-10 h-10 inline-flex items-center justify-center rounded-lg btn-press"
                        style={{ color: "var(--text-subtle)" }}
                      >
                        <Trash2 size={16} />
                      </button>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>

          {showPagination && (
            <nav
              aria-label="History pagination"
              className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t text-sm"
              style={{ borderColor: "var(--border)" }}
            >
              <p className="text-xs tabular-nums" style={{ color: "var(--text-muted)" }}>
                Showing {start}–{end} of {state.matchingCount} · Page {state.pageIndex + 1} of {totalPages}
              </p>
              <div className="flex items-center gap-2">
                <Button
                  size="sm"
                  variant="secondary"
                  icon={<ChevronLeft size={15} aria-hidden="true" />}
                  disabled={state.pageIndex === 0 || state.loading}
                  onClick={handlePrevPage}
                >
                  Previous
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={!state.hasMore || state.loading}
                  onClick={handleNextPage}
                >
                  Next <ChevronRight size={15} aria-hidden="true" />
                </Button>
              </div>
            </nav>
          )}
        </>
      )}
    </section>
  );
}
