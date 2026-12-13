export type ThemeMode = "light" | "dark";
export type AccentColor = "blue" | "green" | "amber" | "plum";

export const ACCENT_OPTIONS: Array<{ id: AccentColor; label: string; swatch: string }> = [
  { id: "blue", label: "Blue", swatch: "#1D4ED8" },
  { id: "green", label: "Green", swatch: "#15803D" },
  { id: "amber", label: "Amber", swatch: "#B45309" },
  { id: "plum", label: "Plum", swatch: "#6D28D9" },
];

export const TIER_LABELS: Record<string, string> = {
  primary_academic: "Research paper",
  official_primary: "Official source",
  established_media: "Major outlet",
  general_web: "Web article",
  community_opinion: "Community",
};

export const CONFLICT_LABELS: Record<string, string> = {
  temporal_shift: "Newer update",
  methodology_diff: "Different methods",
  source_quality_gap: "Source reliability",
  unresolved_debate: "Still debated",
};

export const STAGE_LABELS: Record<string, string> = {
  starting: "Starting research",
  planner: "Planning questions",
  search: "Searching sources",
  extract: "Reading pages",
  claims: "Checking quotes",
  skeptic: "Checking opposing views",
  graph: "Comparing sources",
  synthesize: "Writing report",
  complete: "Finished",
};

export function sourceNumber(sid: string): string {
  const m = String(sid || "").match(/^S(\d+)$/);
  return m ? m[1] : String(sid || "");
}

export function agreementLabel(pct: number): string {
  if (pct >= 80) return "Strong agreement";
  if (pct >= 60) return "Mixed views";
  return "Disputed";
}

export function formatDateShort(iso: string): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 10);
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}

export function safeHttpUrl(url: string): string | null {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.toString() : null;
  } catch {
    return null;
  }
}
