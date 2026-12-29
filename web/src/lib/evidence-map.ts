import { MarkerType, type Edge, type Node } from "@xyflow/react";
import type { ReactNode } from "react";
import type { AccentColor, ThemeMode } from "./labels";
import type { AtomicClaim, EdgeRelation, ResearchReport } from "../types";

function formatSourceNumber(sid: string): string {
  const match = String(sid || "").match(/^S(\d+)$/);
  return match ? match[1] : String(sid || "");
}

export type EvidenceMapFilter = "all" | "disagreements";

export interface EvidenceMapViewport {
  x: number;
  y: number;
  zoom: number;
}

export interface PerReportMapViewState {
  runId: string;
  filter: EvidenceMapFilter;
  viewport: EvidenceMapViewport | null;
  /**
   * Persisted graph selection for this report:
   * - `string`: selected claim node ID
   * - `null`: explicitly deselected in the map (must not revert to an older source selection)
   * - `undefined`: not yet set by map interaction
   */
  selectedNodeId?: string | null;
}

export interface NodeSelectionChangeLike {
  type: string;
  id?: string;
  selected?: boolean;
}

export interface EvidenceMapColors {
  bg: string;
  surface: string;
  surface2: string;
  border: string;
  text: string;
  muted: string;
  accent: string;
  ok: string;
  caution: string;
  cautionBorder: string;
  gridDot: string;
}

export const EDGE_LABELS: Record<EdgeRelation, string> = {
  supports: "Agrees",
  contradicts: "Disagrees",
  supersedes: "Updates",
  nuances: "Adds detail",
};

export const COLUMN_WIDTH = 270;
export const NODE_WIDTH = 236;
export const ROW_HEIGHT = 128;

export const DEFAULT_EVIDENCE_MAP_VIEWPORT: EvidenceMapViewport = {
  x: 16,
  y: 16,
  zoom: 0.85,
};

/**
 * Canonical theme tokens matching `web/src/index.css`.
 * Used immediately during render (and SSR/tests) so Evidence Map never reads stale
 * pre-effect CSS custom properties when light/dark/system mode or accent changes.
 */
export const EVIDENCE_MAP_THEME_TOKENS: Record<ThemeMode, Omit<EvidenceMapColors, "accent">> = {
  light: {
    bg: "#FAF9F7",
    surface: "#FFFFFF",
    surface2: "#F2F0EC",
    border: "#C9C4BB",
    text: "#18181B",
    muted: "#52525B",
    ok: "#166534",
    caution: "#92400E",
    cautionBorder: "#FCD34D",
    gridDot: "#C9C4BB",
  },
  dark: {
    bg: "#121316",
    surface: "#1A1C21",
    surface2: "#23262D",
    border: "#434957",
    text: "#F4F4F5",
    muted: "#A1A1AA",
    ok: "#86EFAC",
    caution: "#FCD34D",
    cautionBorder: "#6B4F0E",
    gridDot: "#434957",
  },
};

export const EVIDENCE_MAP_ACCENT_TOKENS: Record<ThemeMode, Record<AccentColor, string>> = {
  light: {
    blue: "#1D4ED8",
    ocean: "#0E7490",
    plum: "#6D28D9",
    ink: "#27272A",
  },
  dark: {
    blue: "#60A5FA",
    ocean: "#22D3EE",
    plum: "#C084FC",
    ink: "#E4E4E7",
  },
};

/**
 * Resolve Evidence Map colors for `(theme, accent)`.
 * Only reads computed CSS variables from `rootEl` when the DOM attributes already match
 * the requested `(theme, accent)`; otherwise returns canonical theme/accent tokens directly
 * so theme or accent toggles never render stale previous-theme colors.
 */
export function resolveEvidenceMapColors(
  theme: ThemeMode,
  accent: AccentColor,
  rootEl?: Element | null
): EvidenceMapColors {
  const base = EVIDENCE_MAP_THEME_TOKENS[theme] ?? EVIDENCE_MAP_THEME_TOKENS.light;
  const accentHex =
    EVIDENCE_MAP_ACCENT_TOKENS[theme]?.[accent] ?? EVIDENCE_MAP_ACCENT_TOKENS.light.blue;
  const defaults: EvidenceMapColors = { ...base, accent: accentHex };

  const el =
    rootEl !== undefined
      ? rootEl
      : typeof document !== "undefined"
      ? document.documentElement
      : null;

  if (!el || typeof getComputedStyle !== "function") {
    return defaults;
  }
  if (el.getAttribute("data-theme") !== theme || el.getAttribute("data-accent") !== accent) {
    return defaults;
  }

  const styles = getComputedStyle(el);
  const readVar = (name: string, fallback: string) => {
    const raw = styles.getPropertyValue(name).trim();
    return raw || fallback;
  };
  const border = readVar("--border-strong", defaults.border);
  return {
    bg: readVar("--bg", defaults.bg),
    surface: readVar("--surface", defaults.surface),
    surface2: readVar("--surface-2", defaults.surface2),
    border,
    text: readVar("--text", defaults.text),
    muted: readVar("--text-muted", defaults.muted),
    accent: readVar("--accent", defaults.accent),
    ok: readVar("--ok-text", defaults.ok),
    caution: readVar("--caution-text", defaults.caution),
    cautionBorder: readVar("--caution-border", defaults.cautionBorder),
    gridDot: border,
  };
}

export function areEvidenceMapColorsEqual(a: EvidenceMapColors, b: EvidenceMapColors): boolean {
  return (
    a.bg === b.bg &&
    a.surface === b.surface &&
    a.surface2 === b.surface2 &&
    a.border === b.border &&
    a.text === b.text &&
    a.muted === b.muted &&
    a.accent === b.accent &&
    a.ok === b.ok &&
    a.caution === b.caution &&
    a.cautionBorder === b.cautionBorder &&
    a.gridDot === b.gridDot
  );
}

/**
 * ReactFlow instance key scoped to `runId`, layout mode, and link filter.
 * Deliberately excludes `theme` and `accent` so toggling appearance preserves
 * pan/zoom viewport and selection on the same report, while switching reports
 * mounts a fresh canvas without transferring viewport or selection.
 */
export function buildEvidenceMapInstanceKey(
  runId: string,
  fullscreen: boolean,
  filter: EvidenceMapFilter
): string {
  return `${runId}::${fullscreen ? "full" : "panel"}::${filter}`;
}

export function resolvePerReportMapState(
  saved: PerReportMapViewState | null,
  runId: string | null
): {
  filter: EvidenceMapFilter;
  viewport: EvidenceMapViewport | null;
  selectedNodeId: string | null | undefined;
} {
  if (!saved || !runId || saved.runId !== runId) {
    return { filter: "all", viewport: null, selectedNodeId: undefined };
  }
  return {
    filter: saved.filter,
    viewport: saved.viewport,
    selectedNodeId: saved.selectedNodeId,
  };
}

/**
 * Synchronize an explicit claim selection or deselection (`string | null`) from the Source Drawer
 * or Report Viewer into the per-report saved Evidence Map state.
 *
 * Ignores `undefined` so plain tab switches or browsing the source list preserve existing Map selection.
 */
export function syncSavedMapSelection(
  saved: PerReportMapViewState | null,
  runId: string | null,
  claimId: string | null | undefined
): PerReportMapViewState | null {
  if (!runId || claimId === undefined) {
    return saved;
  }
  const current = resolvePerReportMapState(saved, runId);
  return {
    runId,
    filter: current.filter,
    viewport: current.viewport,
    selectedNodeId: claimId,
  };
}

export function resolveInitialMapSelection(
  initialSelectedNodeId: string | null | undefined,
  selectedClaimId: string | null | undefined,
  validClaimIds: ReadonlySet<string>
): string | null {
  if (initialSelectedNodeId !== undefined) {
    return initialSelectedNodeId !== null && validClaimIds.has(initialSelectedNodeId)
      ? initialSelectedNodeId
      : null;
  }
  return selectedClaimId && validClaimIds.has(selectedClaimId) ? selectedClaimId : null;
}

/**
 * Derive the next controlled single-node selection from React Flow `onNodesChange` events.
 * Handles keyboard/pointer selection and canvas pane deselection without mutating node layout.
 */
export function applySelectionNodeChanges(
  currentSelectedId: string | null,
  changes: readonly NodeSelectionChangeLike[],
  validClaimIds: ReadonlySet<string>
): string | null {
  let sawRelevantChange = false;
  let explicitSelect: string | null = null;
  let deselectedCurrent = false;

  for (const change of changes) {
    if (change.type !== "select" || typeof change.id !== "string") continue;
    if (change.selected === true) {
      if (validClaimIds.has(change.id)) {
        explicitSelect = change.id;
        sawRelevantChange = true;
      }
    } else if (change.selected === false && change.id === currentSelectedId) {
      deselectedCurrent = true;
      sawRelevantChange = true;
    }
  }

  if (!sawRelevantChange) return currentSelectedId;
  if (explicitSelect !== null) return explicitSelect;
  if (deselectedCurrent) return null;
  return currentSelectedId;
}

export interface BuildEvidenceMapOptions {
  report: ResearchReport | null;
  filter: EvidenceMapFilter;
  colors: EvidenceMapColors;
  selectedNodeId?: string | null;
  renderClaimLabel?: (claim: AtomicClaim, colors: EvidenceMapColors, statusColor: string) => ReactNode;
}

export function buildEvidenceMapElements({
  report,
  filter,
  colors,
  selectedNodeId = null,
  renderClaimLabel,
}: BuildEvidenceMapOptions): {
  nodes: Node[];
  edges: Edge[];
  linkCount: number;
  columnCount: number;
} {
  if (!report) {
    return { nodes: [], edges: [], linkCount: 0, columnCount: 0 };
  }

  const graph = report.evidence_graph;
  const relevantEdges = graph.edges.filter((e) =>
    filter === "all" ? true : e.relation === "contradicts" || e.relation === "supersedes"
  );
  const conflictClaimIds = new Set(graph.conflicts.flatMap((k) => [...k.claim_a_ids, ...k.claim_b_ids]));
  const linkedIds = new Set(relevantEdges.flatMap((e) => [e.source_claim_id, e.target_claim_id]));
  const claims =
    filter === "all"
      ? graph.claims
      : graph.claims.filter((cl) => linkedIds.has(cl.claim_id) || conflictClaimIds.has(cl.claim_id));

  const clusters: string[] = [];
  claims.forEach((cl) => {
    if (!clusters.includes(cl.topic_cluster)) clusters.push(cl.topic_cluster);
  });

  const builtNodes: Node[] = [];
  clusters.forEach((cluster, ci) => {
    builtNodes.push({
      id: `cluster-${ci}`,
      position: { x: ci * COLUMN_WIDTH, y: 0 },
      selectable: false,
      draggable: false,
      connectable: false,
      data: { label: cluster },
      style: {
        width: NODE_WIDTH,
        background: colors.surface2,
        color: colors.text,
        border: "none",
        borderRadius: 8,
        padding: "6px 10px",
        fontWeight: 700,
        fontSize: 12,
        textAlign: "left",
      },
    });
    claims
      .filter((cl) => cl.topic_cluster === cluster)
      .forEach((claim, ri) => {
        const inConflict = conflictClaimIds.has(claim.claim_id);
        const statusColor = claim.quote_verified ? colors.ok : colors.caution;
        builtNodes.push({
          id: claim.claim_id,
          position: { x: ci * COLUMN_WIDTH, y: 52 + ri * ROW_HEIGHT },
          selected: selectedNodeId === claim.claim_id,
          connectable: false,
          ariaLabel: `Source ${formatSourceNumber(claim.source_id)}: ${claim.statement}`,
          data: {
            label: renderClaimLabel
              ? renderClaimLabel(claim, colors, statusColor)
              : `Source ${formatSourceNumber(claim.source_id)}: ${claim.statement}`,
          },
          style: {
            width: NODE_WIDTH,
            background: colors.surface,
            color: colors.text,
            border: `1.5px solid ${inConflict ? colors.cautionBorder : colors.border}`,
            borderLeft: `4px solid ${statusColor}`,
            borderRadius: 10,
            padding: 10,
          },
        });
      });
  });

  const visibleIds = new Set(claims.map((cl) => cl.claim_id));
  const builtEdges: Edge[] = relevantEdges
    .filter((e) => visibleIds.has(e.source_claim_id) && visibleIds.has(e.target_claim_id))
    .map((edge) => {
      const stroke =
        edge.relation === "supports"
          ? colors.ok
          : edge.relation === "contradicts"
          ? colors.caution
          : edge.relation === "supersedes"
          ? colors.accent
          : colors.muted;
      return {
        id: edge.edge_id,
        source: edge.source_claim_id,
        target: edge.target_claim_id,
        label: EDGE_LABELS[edge.relation] || edge.relation,
        labelStyle: { fill: stroke, fontSize: 10, fontWeight: 700 },
        labelBgStyle: { fill: colors.surface, fillOpacity: 0.95 },
        labelBgPadding: [4, 2] as [number, number],
        style: {
          stroke,
          strokeWidth: edge.relation === "contradicts" ? 2.4 : 1.6,
          strokeDasharray: edge.relation === "contradicts" ? "6 4" : undefined,
        },
        markerEnd: { type: MarkerType.ArrowClosed, color: stroke },
      };
    });

  return { nodes: builtNodes, edges: builtEdges, linkCount: builtEdges.length, columnCount: clusters.length };
}
