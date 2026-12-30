import type { Depth } from "./api";

export interface ResearchOptions {
  depth: Depth;
  enableSkeptic: boolean;
  useCache: boolean;
}

export interface ResearchStartPayload {
  topic: string;
  depth: Depth;
  use_cache: boolean;
  enable_skeptic: boolean;
}

export const RESEARCH_OPTIONS_STORAGE_KEY = "evidentia_options";

export const DEFAULT_RESEARCH_OPTIONS: ResearchOptions = {
  depth: "standard",
  enableSkeptic: true,
  useCache: true,
};

const VALID_DEPTHS = new Set<Depth>(["quick", "standard", "deep"]);

interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export function parseStoredResearchOptions(raw: string | null | undefined): ResearchOptions {
  if (!raw) return { ...DEFAULT_RESEARCH_OPTIONS };
  try {
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object" && VALID_DEPTHS.has(parsed.depth)) {
      return {
        depth: parsed.depth as Depth,
        enableSkeptic: parsed.enableSkeptic !== false,
        useCache: parsed.useCache !== false,
      };
    }
  } catch {
    // ignore malformed storage values and fall back to defaults
  }
  return { ...DEFAULT_RESEARCH_OPTIONS };
}

export function loadResearchOptions(storage?: StorageLike | null): ResearchOptions {
  try {
    const target = storage !== undefined ? storage : typeof localStorage !== "undefined" ? localStorage : null;
    if (!target) return { ...DEFAULT_RESEARCH_OPTIONS };
    return parseStoredResearchOptions(target.getItem(RESEARCH_OPTIONS_STORAGE_KEY));
  } catch {
    return { ...DEFAULT_RESEARCH_OPTIONS };
  }
}

export function saveResearchOptions(options: ResearchOptions, storage?: StorageLike | null): boolean {
  try {
    const target = storage !== undefined ? storage : typeof localStorage !== "undefined" ? localStorage : null;
    if (!target) return false;
    target.setItem(RESEARCH_OPTIONS_STORAGE_KEY, JSON.stringify(options));
    return true;
  } catch {
    return false;
  }
}

/** Build the exact POST /api/research payload from the topic and active options. */
export function buildResearchStartPayload(
  topic: string,
  options: ResearchOptions,
  override?: Partial<ResearchOptions>
): ResearchStartPayload {
  const effective: ResearchOptions = { ...options, ...override };
  return {
    topic: topic.trim(),
    depth: effective.depth,
    use_cache: effective.useCache,
    enable_skeptic: effective.enableSkeptic,
  };
}
