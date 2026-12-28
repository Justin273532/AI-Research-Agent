import type { DateProvenance } from "../types";

export type ThemePreference = "light" | "dark" | "system";
export type ThemeMode = "light" | "dark";
export type AccentColor = "blue" | "ocean" | "plum" | "ink";

export const ACCENT_OPTIONS: Array<{ id: AccentColor; label: string; swatch: string }> = [
  { id: "blue", label: "Blue", swatch: "#1D4ED8" },
  { id: "ocean", label: "Ocean", swatch: "#0E7490" },
  { id: "plum", label: "Plum", swatch: "#6D28D9" },
  { id: "ink", label: "Ink", swatch: "#27272A" },
];

export const TIER_LABELS: Record<string, string> = {
  primary_academic: "Research paper",
  official_primary: "Official source",
  established_media: "Major outlet",
  general_web: "Web article",
  community_opinion: "Community discussion",
};

export const TIER_ORDER = [
  "primary_academic",
  "official_primary",
  "established_media",
  "general_web",
  "community_opinion",
] as const;

export const CONFLICT_LABELS: Record<string, string> = {
  temporal_shift: "Newer data",
  methodology_diff: "Different methods",
  source_quality_gap: "Source reliability",
  unresolved_debate: "Genuine debate",
};

export const CONFLICT_HELP: Record<string, string> = {
  temporal_shift: "A newer source updates or replaces an older figure.",
  methodology_diff: "Sources measure different things or use different methods.",
  source_quality_gap: "A weaker source disagrees with a stronger, more primary one.",
  unresolved_debate: "Credible sources genuinely disagree.",
};

export const STAGE_LABELS: Record<string, string> = {
  starting: "Starting",
  planner: "Planning the research",
  search: "Searching sources",
  extract: "Reading pages",
  claims: "Checking quotes",
  skeptic: "Looking for opposing evidence",
  graph: "Comparing sources",
  synthesize: "Writing the report",
  complete: "Finished",
};

/** Pipeline stages in execution order (used for the live progress stepper). */
export const STAGE_ORDER = ["planner", "search", "extract", "claims", "skeptic", "graph", "synthesize"] as const;

export type DepthId = "quick" | "standard" | "deep";
export type DepthBudgetStatus = "loading" | "ready" | "unavailable";

export const DEFAULT_DEPTH_BUDGETS: Record<DepthId, number> = {
  quick: 5,
  standard: 10,
  deep: 14,
};

export interface DepthOption {
  id: DepthId;
  label: string;
  maxSources: number | null;
  defaultSources: number;
  duration: string;
  hint: string;
}

const DEPTH_META: Array<{ id: DepthId; label: string; duration: string }> = [
  { id: "quick", label: "Brief", duration: "about 1 min" },
  { id: "standard", label: "Balanced", duration: "2–3 min" },
  { id: "deep", label: "Thorough", duration: "3–5 min" },
];

export function resolveDepthBudgetStatus(
  health: { depth_budgets?: Partial<Record<DepthId, number>> | null } | null | undefined,
  healthError: boolean
): DepthBudgetStatus {
  if (health?.depth_budgets) return "ready";
  if (healthError || health) return "unavailable";
  return "loading";
}

export function getDepthOptions(
  depthBudgets?: Partial<Record<DepthId, number>> | null,
  status: DepthBudgetStatus = depthBudgets ? "ready" : "unavailable"
): DepthOption[] {
  return DEPTH_META.map((meta) => {
    const raw = depthBudgets?.[meta.id];
    const hasEffective = typeof raw === "number" && Number.isFinite(raw) && raw >= 1;
    const maxSources = hasEffective ? Math.floor(raw) : null;
    const defaultSources = DEFAULT_DEPTH_BUDGETS[meta.id];
    const limitLabel =
      maxSources !== null
        ? `up to ${pluralize(maxSources, "source")}`
        : status === "loading"
        ? "loading source limit"
        : "source limit unavailable";
    return {
      id: meta.id,
      label: meta.label,
      maxSources,
      defaultSources,
      duration: meta.duration,
      hint: `${limitLabel} · ${meta.duration}`,
    };
  });
}

export const DEPTH_OPTIONS: DepthOption[] = getDepthOptions(DEFAULT_DEPTH_BUDGETS, "ready");

export function depthLabel(depth: string): string {
  return DEPTH_OPTIONS.find((d) => d.id === depth)?.label || depth;
}

export function sourceNumber(sid: string): string {
  const m = String(sid || "").match(/^S(\d+)$/);
  return m ? m[1] : String(sid || "");
}

const MIN_SUPPORTED_DATE_YEAR = 1900;
const FULL_DATE_RE = /^([0-9]{4})([-/.])([0-9]{1,2})\2([0-9]{1,2})(?:[Zz]|(?:[Tt]|[ \t]+)(.+))?$/;
const YEAR_MONTH_RE = /^([0-9]{4})([-/.])([0-9]{1,2})$/;
const TIME_SUFFIX_RE =
  /^([0-9]{1,2}):([0-9]{2})(?::([0-9]{2})(?:\.[0-9]{1,9})?)?(?:[ \t]*(?:[Zz]|UTC|GMT|([+-])([0-9]{2})(?::?([0-9]{2}))?))?$/i;

interface ParsedCalendarDate {
  year: number;
  month: number;
  day: number | null;
}

function isValidTimeSuffix(rawTime: string): boolean {
  const m = rawTime.trim().match(TIME_SUFFIX_RE);
  if (!m) return false;
  const hour = Number(m[1]);
  const minute = Number(m[2]);
  const second = m[3] !== undefined ? Number(m[3]) : 0;
  if (hour < 0 || hour > 23 || minute < 0 || minute > 59 || second < 0 || second > 60) {
    return false;
  }
  if (m[4] !== undefined) {
    const offH = Number(m[5]);
    const offM = m[6] !== undefined ? Number(m[6]) : 0;
    if (offH < 0 || offH > 23 || offM < 0 || offM > 59) {
      return false;
    }
  }
  return true;
}

function parseStrictCalendarDate(
  raw: string | null | undefined,
  options?: { enforceSupportedRange?: boolean; now?: Date }
): ParsedCalendarDate | null {
  if (!raw || typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 128) return null;

  const enforceRange = options?.enforceSupportedRange ?? false;
  const maxYear = (options?.now ?? new Date()).getUTCFullYear() + 1;
  const yearInRange = (year: number) =>
    !enforceRange || (year >= MIN_SUPPORTED_DATE_YEAR && year <= maxYear);

  const fullMatch = trimmed.match(FULL_DATE_RE);
  if (fullMatch) {
    const year = Number(fullMatch[1]);
    const month = Number(fullMatch[3]);
    const day = Number(fullMatch[4]);
    const timePart = fullMatch[5];
    if (timePart !== undefined && !isValidTimeSuffix(timePart)) return null;
    if (!yearInRange(year) || month < 1 || month > 12 || day < 1 || day > 31) return null;
    const local = new Date(year, month - 1, day);
    if (
      Number.isNaN(local.getTime()) ||
      local.getFullYear() !== year ||
      local.getMonth() !== month - 1 ||
      local.getDate() !== day
    ) {
      return null;
    }
    return { year, month, day };
  }

  const ymMatch = trimmed.match(YEAR_MONTH_RE);
  if (ymMatch) {
    const year = Number(ymMatch[1]);
    const month = Number(ymMatch[3]);
    if (!yearInRange(year) || month < 1 || month > 12) return null;
    return { year, month, day: null };
  }

  return null;
}

function formatParsedCalendarDate(parsed: ParsedCalendarDate): string {
  const local = new Date(parsed.year, parsed.month - 1, parsed.day ?? 1);
  return local.toLocaleDateString(
    undefined,
    parsed.day !== null
      ? { month: "short", day: "numeric", year: "numeric" }
      : { month: "short", year: "numeric" }
  );
}

export function formatDateShort(iso: string | null | undefined): string {
  const parsed = parseStrictCalendarDate(iso);
  if (!parsed) return "";
  return formatParsedCalendarDate(parsed);
}

export function formatSourceDate(
  publishedDate: string | null | undefined,
  dateProvenance?: DateProvenance | null,
  now?: Date
): string {
  const parsed = parseStrictCalendarDate(publishedDate, {
    enforceSupportedRange: true,
    now,
  });
  if (!parsed) return "";
  const short = formatParsedCalendarDate(parsed);
  if (dateProvenance === "published") return `Published ${short}`;
  if (dateProvenance === "modified") return `Updated ${short}`;
  if (dateProvenance === "created") return `Created ${short}`;
  return `Date ${short}`;
}

export function formatRelative(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const diff = Date.now() - d.getTime();
  const minutes = Math.round(diff / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  const days = Math.round(hours / 24);
  if (days < 7) return `${days} d ago`;
  return formatDateShort(iso);
}

export function formatDuration(ms: number): string {
  const totalSec = Math.max(0, Math.round(ms / 1000));
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  return m > 0 ? `${m}m ${s.toString().padStart(2, "0")}s` : `${s}s`;
}

export function safeHttpUrl(url: string): string | null {
  if (typeof url !== "string") return null;
  const trimmed = url.trim();
  if (!trimmed || /[\x00-\x1f\x7f]/.test(trimmed)) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    if (parsed.username || parsed.password) return null;
    return parsed.toString();
  } catch {
    return null;
  }
}

export function isSameUrlText(text: string, safeUrl: string, rawHref?: string): boolean {
  const trimmed = text.trim();
  if (!trimmed) return false;
  if (trimmed === safeUrl || (rawHref && trimmed === rawHref.trim())) return true;
  return safeHttpUrl(trimmed) === safeUrl;
}

export function pluralize(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`;
}
