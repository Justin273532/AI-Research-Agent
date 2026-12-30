/**
 * Pure selection helpers for Quality Checks benchmark count control.
 * Derives the effective question limit from available benchmarks plus any explicit user choice,
 * avoiding stale initial defaults when benchmark metadata loads asynchronously.
 */

export const DEFAULT_EVAL_LIMIT = 2;
export const MAX_EVAL_LIMIT = 10;

export function getSelectableEvalMax(benchmarkCount: number): number {
  if (typeof benchmarkCount !== "number" || !Number.isFinite(benchmarkCount) || benchmarkCount <= 0) {
    return 0;
  }
  return Math.min(MAX_EVAL_LIMIT, Math.floor(benchmarkCount));
}

export function getEvalLimitOptions(benchmarkCount: number): number[] {
  const max = getSelectableEvalMax(benchmarkCount);
  return Array.from({ length: max }, (_, idx) => idx + 1);
}

/**
 * Resolve the effective question limit for the Quality Checks control:
 * - Returns `null` when no benchmarks are available (never fabricates an invalid selection).
 * - Defaults to `min(2, max)` until the user makes an explicit choice (`2` when >=2 exist, `1` when 1 exists).
 * - Preserves an explicit user choice across data refreshes, clamping only if the available count shrinks below it.
 */
export function resolveEvalLimit(benchmarkCount: number, manualLimit: number | null): number | null {
  const max = getSelectableEvalMax(benchmarkCount);
  if (max === 0) return null;
  if (manualLimit === null || !Number.isFinite(manualLimit)) {
    return Math.min(DEFAULT_EVAL_LIMIT, max);
  }
  const normalized = Math.floor(manualLimit);
  if (normalized < 1) return 1;
  if (normalized > max) return max;
  return normalized;
}

/** Parse a `<select>` change event value into a valid manual limit, or `null` if invalid. */
export function parseManualEvalLimit(rawValue: string, benchmarkCount: number): number | null {
  const max = getSelectableEvalMax(benchmarkCount);
  if (max === 0 || !/^\d+$/.test(rawValue.trim())) return null;
  const parsed = Number(rawValue.trim());
  if (!Number.isSafeInteger(parsed) || parsed < 1 || parsed > max) return null;
  return parsed;
}
