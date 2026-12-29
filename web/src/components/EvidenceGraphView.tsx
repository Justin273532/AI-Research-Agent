import { useEffect, useId, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Background, Controls, ReactFlow } from "@xyflow/react";
import { Maximize2, Minimize2 } from "lucide-react";
import {
  applySelectionNodeChanges,
  areEvidenceMapColorsEqual,
  buildEvidenceMapElements,
  buildEvidenceMapInstanceKey,
  DEFAULT_EVIDENCE_MAP_VIEWPORT,
  resolveEvidenceMapColors,
  resolveInitialMapSelection,
  type EvidenceMapColors,
  type EvidenceMapFilter,
  type EvidenceMapViewport,
  type PerReportMapViewState,
} from "../lib/evidence-map";
import { sourceNumber, type AccentColor, type ThemeMode } from "../lib/labels";
import {
  handleModalTabKey,
  lockBackgroundForModal,
  restoreFocusIfConnected,
} from "../lib/modal-a11y";
import type { AtomicClaim, ResearchReport } from "../types";
import { Button } from "./ui";

interface EvidenceGraphViewProps {
  report: ResearchReport | null;
  theme: ThemeMode;
  accent: AccentColor;
  selectedClaimId?: string | null;
  initialFilter?: EvidenceMapFilter;
  initialViewport?: EvidenceMapViewport | null;
  initialSelectedNodeId?: string | null;
  onViewStateChange?: (state: PerReportMapViewState) => void;
  onSelectSource: (sourceId: string, highlightClaimId?: string) => void;
}

function renderClaimCard(claim: AtomicClaim, colors: EvidenceMapColors, statusColor: string) {
  return (
    <div className="text-left">
      <div className="text-[11px] font-semibold flex items-center justify-between gap-2">
        <span style={{ color: colors.accent }}>Source {sourceNumber(claim.source_id)}</span>
        <span style={{ color: statusColor }}>{claim.quote_verified ? "Confirmed" : "Needs check"}</span>
      </div>
      <div className="text-xs line-clamp-3 mt-1 leading-snug" style={{ color: colors.text }}>
        {claim.statement}
      </div>
    </div>
  );
}

export function EvidenceGraphView({
  report,
  theme,
  accent,
  selectedClaimId = null,
  initialFilter = "all",
  initialViewport = null,
  initialSelectedNodeId,
  onViewStateChange,
  onSelectSource,
}: EvidenceGraphViewProps) {
  const reportId = report?.run_id ?? null;
  const claimIdSet = useMemo(
    () => new Set(report ? report.evidence_graph.claims.map((cl) => cl.claim_id) : []),
    [report]
  );

  const [prevReportId, setPrevReportId] = useState<string | null>(reportId);
  const [prevSelectedClaimId, setPrevSelectedClaimId] = useState<string | null>(selectedClaimId);
  const [filter, setFilter] = useState<EvidenceMapFilter>(initialFilter);
  const [fullscreen, setFullscreen] = useState(false);
  const [panelViewport, setPanelViewport] = useState<EvidenceMapViewport | null>(initialViewport);
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(() =>
    resolveInitialMapSelection(initialSelectedNodeId, selectedClaimId, claimIdSet)
  );

  const dialogTitleId = useId();
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const fullscreenTriggerRef = useRef<HTMLButtonElement | null>(null);
  const shouldRestoreFocusRef = useRef(false);

  // Reset graph filter, fullscreen, viewport, and node selection synchronously on report switch
  // so no visual state ever leaks between reports, while preserving same-report interactions.
  if (reportId !== prevReportId) {
    setPrevReportId(reportId);
    setPrevSelectedClaimId(selectedClaimId);
    setFilter("all");
    shouldRestoreFocusRef.current = false;
    setFullscreen(false);
    setPanelViewport(null);
    setSelectedNodeId(null);
  } else if (selectedClaimId !== prevSelectedClaimId) {
    setPrevSelectedClaimId(selectedClaimId);
    setSelectedNodeId(selectedClaimId && claimIdSet.has(selectedClaimId) ? selectedClaimId : null);
  }

  // Always derive layout-safe colors for the current (theme, accent) without reading stale
  // pre-effect CSS variables during render; reconcile with live CSS custom properties post-commit.
  const baseColors = useMemo(() => resolveEvidenceMapColors(theme, accent), [theme, accent]);
  const [computedOverride, setComputedOverride] = useState<{
    theme: ThemeMode;
    accent: AccentColor;
    colors: EvidenceMapColors;
  } | null>(null);

  useEffect(() => {
    const synced = resolveEvidenceMapColors(theme, accent);
    setComputedOverride((prev) => {
      if (prev && prev.theme === theme && prev.accent === accent && areEvidenceMapColorsEqual(prev.colors, synced)) {
        return prev;
      }
      return areEvidenceMapColorsEqual(baseColors, synced) ? null : { theme, accent, colors: synced };
    });
  }, [theme, accent, baseColors]);

  const colors =
    computedOverride && computedOverride.theme === theme && computedOverride.accent === accent
      ? computedOverride.colors
      : baseColors;

  useEffect(() => {
    if (!fullscreen) {
      if (shouldRestoreFocusRef.current) {
        shouldRestoreFocusRef.current = false;
        restoreFocusIfConnected(fullscreenTriggerRef.current);
      }
      return;
    }
    if (typeof document === "undefined") return;
    const dialogEl = dialogRef.current;
    const unlockBackground = dialogEl ? lockBackgroundForModal(dialogEl, document) : () => {};

    // Move keyboard focus into the fullscreen dialog immediately on open.
    if (closeBtnRef.current) {
      closeBtnRef.current.focus();
    } else {
      dialogEl?.focus();
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        setFullscreen(false);
        return;
      }
      if (e.key === "Tab" && dialogEl) {
        handleModalTabKey(e, dialogEl, document.activeElement);
      }
    };

    // Capture phase ensures Escape closes the dialog before React Flow consumes it on a focused node.
    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      document.removeEventListener("keydown", onKeyDown, true);
      unlockBackground();
    };
  }, [fullscreen]);

  const { nodes, edges, linkCount, columnCount } = useMemo(
    () =>
      buildEvidenceMapElements({
        report,
        filter,
        colors,
        selectedNodeId,
        renderClaimLabel: renderClaimCard,
      }),
    [report, filter, colors, selectedNodeId]
  );

  if (!report) {
    return (
      <p className="rounded-xl border p-6 text-center text-sm" style={{ background: "var(--bg)", borderColor: "var(--border)", color: "var(--text-muted)" }}>
        The evidence map appears once the report is ready.
      </p>
    );
  }

  const legend = [
    { label: "Agrees", color: "var(--ok-text)", dashed: false },
    { label: "Disagrees", color: "var(--caution-text)", dashed: true },
    { label: "Updates", color: "var(--accent)", dashed: false },
    { label: "Adds detail", color: "var(--text-muted)", dashed: false },
  ];

  const hasSavedPanelViewport = !fullscreen && panelViewport !== null;
  const fitAll = fullscreen || (!hasSavedPanelViewport && columnCount <= 1);
  const flowKey = buildEvidenceMapInstanceKey(report.run_id, fullscreen, filter);

  const persistViewState = (
    nextFilter: EvidenceMapFilter,
    nextViewport: EvidenceMapViewport | null,
    nextSelectedNodeId: string | null
  ) => {
    onViewStateChange?.({
      runId: report.run_id,
      filter: nextFilter,
      viewport: nextViewport,
      selectedNodeId: nextSelectedNodeId,
    });
  };

  const commitSelection = (nextSelectedNodeId: string | null) => {
    setSelectedNodeId(nextSelectedNodeId);
    persistViewState(filter, panelViewport, nextSelectedNodeId);
  };

  const handleFilterChange = (nextFilter: EvidenceMapFilter) => {
    if (nextFilter === filter) return;
    const filteredElements = buildEvidenceMapElements({
      report,
      filter: nextFilter,
      colors,
      selectedNodeId,
    });
    const nextSelected =
      selectedNodeId && filteredElements.nodes.some((n) => n.id === selectedNodeId) ? selectedNodeId : null;
    setFilter(nextFilter);
    setPanelViewport(null);
    setSelectedNodeId(nextSelected);
    persistViewState(nextFilter, null, nextSelected);
  };

  const openFullscreen = () => {
    shouldRestoreFocusRef.current = true;
    setFullscreen(true);
  };

  const closeFullscreen = () => {
    setFullscreen(false);
  };

  const canvas = (
    <div
      className={`rounded-xl border overflow-hidden ${fullscreen ? "flex-1 min-h-0" : "h-[480px]"}`}
      style={{ background: colors.bg, borderColor: "var(--border)" }}
    >
      <ReactFlow
        key={flowKey}
        colorMode={theme}
        nodes={nodes}
        edges={edges}
        // Fitting several topic columns into the narrow side panel makes the cards unreadable,
        // so the panel opens at a legible zoom on the first column and preserves user pan/zoom
        // for the same report without carrying it across reports.
        fitView={fitAll}
        fitViewOptions={{ padding: 0.15 }}
        defaultViewport={
          fullscreen ? DEFAULT_EVIDENCE_MAP_VIEWPORT : panelViewport ?? DEFAULT_EVIDENCE_MAP_VIEWPORT
        }
        minZoom={0.2}
        nodesConnectable={false}
        proOptions={{ hideAttribution: false }}
        onNodesChange={(changes) => {
          const nextSelected = applySelectionNodeChanges(selectedNodeId, changes, claimIdSet);
          if (nextSelected !== selectedNodeId) {
            commitSelection(nextSelected);
          }
        }}
        onPaneClick={() => {
          if (selectedNodeId !== null) {
            commitSelection(null);
          }
        }}
        onMoveEnd={(_, nextViewport) => {
          if (fullscreen) return;
          setPanelViewport(nextViewport);
          persistViewState(filter, nextViewport, selectedNodeId);
        }}
        onNodeClick={(_, node) => {
          const claim = report.evidence_graph.claims.find((cl) => cl.claim_id === node.id);
          if (claim) {
            commitSelection(claim.claim_id);
            shouldRestoreFocusRef.current = false;
            setFullscreen(false);
            onSelectSource(claim.source_id, claim.claim_id);
          }
        }}
      >
        <Background bgColor={colors.bg} color={colors.gridDot} gap={24} size={1} />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  );

  const filterControls = (
    <div className="flex gap-1 p-1 rounded-lg border w-fit max-w-full" role="group" aria-label="Filter links" style={{ background: "var(--surface-2)", borderColor: "var(--border)" }}>
      {(
        [
          ["all", "All links"],
          ["disagreements", "Disagreements"],
        ] as const
      ).map(([id, label]) => (
        <button
          key={id}
          type="button"
          aria-pressed={filter === id}
          onClick={() => handleFilterChange(id)}
          className="min-h-[32px] px-2.5 rounded-md text-xs font-semibold"
          style={
            filter === id
              ? { background: "var(--surface)", color: "var(--text)", boxShadow: "var(--shadow-hover)" }
              : { color: "var(--text-muted)" }
          }
        >
          {label}
        </button>
      ))}
    </div>
  );

  const inlineToolbar = (
    <div className="flex flex-wrap items-center justify-between gap-2">
      {filterControls}
      <Button
        ref={fullscreenTriggerRef}
        size="sm"
        variant="ghost"
        icon={<Maximize2 size={15} aria-hidden="true" />}
        onClick={openFullscreen}
      >
        Full screen
      </Button>
    </div>
  );

  const footer = (
    <div className="space-y-1.5">
      <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs" style={{ color: "var(--text-muted)" }} aria-label="Legend">
        {legend.map((l) => (
          <li key={l.label} className="inline-flex items-center gap-1.5">
            <svg width="22" height="6" aria-hidden="true">
              <line x1="0" y1="3" x2="22" y2="3" stroke={l.color} strokeWidth="2.4" strokeDasharray={l.dashed ? "5 3" : undefined} />
            </svg>
            {l.label}
          </li>
        ))}
      </ul>
      <p className="text-xs" style={{ color: "var(--text-subtle)" }}>
        Columns group points by topic{!fitAll && columnCount > 1 ? ` (${columnCount} topics: drag to pan, or open full screen)` : ""}. The coloured edge on each card shows whether its quote was confirmed.
        {linkCount === 0 && " No links between sources were found for this view."} Select a card to read it in its source.
      </p>
    </div>
  );

  if (fullscreen) {
    const fullscreenDialog = (
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={dialogTitleId}
        tabIndex={-1}
        className="evidence-map-fullscreen p-3 sm:p-6 flex flex-col gap-2.5 sm:gap-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex flex-wrap items-center gap-2 sm:gap-3 min-w-0">
            <h2 id={dialogTitleId} className="text-base sm:text-lg font-bold truncate">
              Evidence map
            </h2>
            {filterControls}
          </div>
          <Button
            ref={closeBtnRef}
            size="sm"
            variant="secondary"
            icon={<Minimize2 size={15} aria-hidden="true" />}
            onClick={closeFullscreen}
            aria-label="Close full screen evidence map"
          >
            Close
          </Button>
        </div>
        {canvas}
        <div className="shrink-0 max-h-[24dvh] overflow-y-auto">{footer}</div>
      </div>
    );

    const portalTarget = typeof document !== "undefined" ? document.body : null;
    return (
      <>
        <div
          className="rounded-xl border p-6 text-center text-sm"
          style={{ background: "var(--bg)", borderColor: "var(--border)", color: "var(--text-muted)" }}
        >
          Evidence map is open in full screen.
        </div>
        {portalTarget ? createPortal(fullscreenDialog, portalTarget) : fullscreenDialog}
      </>
    );
  }

  return (
    <div className="space-y-3">
      {inlineToolbar}
      {canvas}
      {footer}
    </div>
  );
}
