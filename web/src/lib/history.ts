import type { RunHistoryPage, RunSummary } from "../types";

export const HISTORY_PAGE_SIZE = 25;

export interface HistoryState {
  items: RunSummary[];
  appliedQuery: string;
  cursorStack: Array<string | null>;
  pageIndex: number;
  nextCursor: string | null;
  hasMore: boolean;
  totalCount: number;
  matchingCount: number;
  loading: boolean;
  error: string | null;
  initialized: boolean;
}

export interface HistoryFetchPlan {
  state: HistoryState;
  query: string;
  cursor: string | null;
}

export function createInitialHistoryState(): HistoryState {
  return {
    items: [],
    appliedQuery: "",
    cursorStack: [null],
    pageIndex: 0,
    nextCursor: null,
    hasMore: false,
    totalCount: 0,
    matchingCount: 0,
    loading: true,
    error: null,
    initialized: false,
  };
}

/** Reset pagination cleanly to page 1 whenever the search query changes. */
export function beginHistoryQuery(prev: HistoryState, rawQuery: string): HistoryFetchPlan {
  const normalized = rawQuery.trim();
  const state: HistoryState = {
    ...prev,
    appliedQuery: normalized,
    cursorStack: [null],
    pageIndex: 0,
    nextCursor: null,
    hasMore: false,
    loading: true,
    error: null,
  };
  return { state, query: normalized, cursor: null };
}

/** Advance to the next cursor page using the server's `next_cursor`. */
export function beginNextHistoryPage(prev: HistoryState): HistoryFetchPlan | null {
  if (prev.loading || !prev.hasMore || !prev.nextCursor) {
    return null;
  }
  const nextIndex = prev.pageIndex + 1;
  const nextStack = [...prev.cursorStack.slice(0, nextIndex), prev.nextCursor];
  const state: HistoryState = {
    ...prev,
    cursorStack: nextStack,
    pageIndex: nextIndex,
    loading: true,
    error: null,
  };
  return { state, query: prev.appliedQuery, cursor: prev.nextCursor };
}

/** Navigate back to the previous page using the saved cursor stack. */
export function beginPrevHistoryPage(prev: HistoryState): HistoryFetchPlan | null {
  if (prev.loading || prev.pageIndex <= 0) {
    return null;
  }
  const prevIndex = prev.pageIndex - 1;
  const targetCursor = prev.cursorStack[prevIndex] ?? null;
  const state: HistoryState = {
    ...prev,
    cursorStack: prev.cursorStack.slice(0, prevIndex + 1),
    pageIndex: prevIndex,
    loading: true,
    error: null,
  };
  return { state, query: prev.appliedQuery, cursor: targetCursor };
}

/** Apply a completed server history page, deduplicating defensively while preserving order. */
export function applyHistoryPageResponse(prev: HistoryState, page: RunHistoryPage): HistoryState {
  const seen = new Set<string>();
  const uniqueItems: RunSummary[] = [];
  for (const item of page.items) {
    if (!seen.has(item.run_id)) {
      seen.add(item.run_id);
      uniqueItems.push(item);
    }
  }
  return {
    ...prev,
    items: uniqueItems,
    appliedQuery: page.query,
    nextCursor: page.has_more ? page.next_cursor : null,
    hasMore: Boolean(page.has_more && page.next_cursor),
    totalCount: Math.max(0, page.total_count),
    matchingCount: Math.max(0, page.matching_count),
    loading: false,
    error: null,
    initialized: true,
  };
}

export function applyHistoryPageError(prev: HistoryState, message: string): HistoryState {
  return {
    ...prev,
    loading: false,
    error: message,
    initialized: true,
  };
}

/**
 * Plan the reload target after deleting a report:
 * - If deleting removed the last visible item on a non-first page, step back one page.
 * - Otherwise reload from the current page cursor so the server backfills the deleted slot.
 */
export function planReloadAfterDelete(prev: HistoryState, deletedRunId: string): HistoryFetchPlan {
  const remaining = prev.items.filter((item) => item.run_id !== deletedRunId);
  const removed = remaining.length !== prev.items.length;
  const nextTotal = removed ? Math.max(0, prev.totalCount - 1) : prev.totalCount;
  const nextMatching = removed ? Math.max(0, prev.matchingCount - 1) : prev.matchingCount;

  if (remaining.length === 0 && prev.pageIndex > 0) {
    const prevIndex = prev.pageIndex - 1;
    const prevCursor = prev.cursorStack[prevIndex] ?? null;
    const state: HistoryState = {
      ...prev,
      items: [],
      cursorStack: prev.cursorStack.slice(0, prevIndex + 1),
      pageIndex: prevIndex,
      totalCount: nextTotal,
      matchingCount: nextMatching,
      loading: true,
      error: null,
    };
    return { state, query: prev.appliedQuery, cursor: prevCursor };
  }

  const currentCursor = prev.cursorStack[prev.pageIndex] ?? null;
  const state: HistoryState = {
    ...prev,
    items: remaining,
    totalCount: nextTotal,
    matchingCount: nextMatching,
    loading: true,
    error: null,
  };
  return { state, query: prev.appliedQuery, cursor: currentCursor };
}

/**
 * Format a keyset-accurate pagination summary without claiming absolute offsets or page totals
 * that can become inconsistent when earlier pages change concurrently.
 */
export function formatHistorySummary(
  state: Pick<HistoryState, "pageIndex" | "items" | "matchingCount" | "hasMore">
): string {
  const shown = state.items.length;
  if (shown === 0 || state.matchingCount === 0) {
    return "";
  }
  const pageNum = state.pageIndex + 1;
  const total = Math.max(shown, state.matchingCount);
  return `Showing ${shown} of ${total} · Page ${pageNum}`;
}
