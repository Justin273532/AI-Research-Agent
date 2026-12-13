import { useEffect, useMemo, useState } from "react";
import { Background, Controls, MarkerType, ReactFlow, type Edge, type Node } from "@xyflow/react";
import { Maximize2, Minimize2 } from "lucide-react";
import { sourceNumber, type AccentColor, type ThemeMode } from "../lib/labels";
import type { EdgeRelation, ResearchReport } from "../types";
import { Button } from "./ui";

interface EvidenceGraphViewProps {
  report: ResearchReport | null;
  theme: ThemeMode;
  accent: AccentColor;
  onSelectSource: (sourceId: string, highlightClaimId?: string) => void;
}

const EDGE_LABELS: Record<EdgeRelation, string> = {
  supports: "Agrees",
  contradicts: "Disagrees",
  supersedes: "Updates",
  nuances: "Adds detail",
};

const COLUMN_WIDTH = 270;
const NODE_WIDTH = 236;
const ROW_HEIGHT = 128;

type Filter = "all" | "disagreements";

function readColors() {
  const styles = getComputedStyle(document.documentElement);
  const v = (name: string, fallback: string) => styles.getPropertyValue(name).trim() || fallback;
  return {
    surface: v("--surface", "#FFFFFF"),
    surface2: v("--surface-2", "#F2F0EC"),
    border: v("--border-strong", "#C9C4BB"),
    text: v("--text", "#18181B"),
    muted: v("--text-muted", "#52525B"),
    accent: v("--accent", "#1D4ED8"),
    ok: v("--ok-text", "#166534"),
    caution: v("--caution-text", "#92400E"),
    cautionBorder: v("--caution-border", "#FCD34D"),
  };
}

export function EvidenceGraphView({ report, theme, accent, onSelectSource }: EvidenceGraphViewProps) {
  const [filter, setFilter] = useState<Filter>("all");
  const [fullscreen, setFullscreen] = useState(false);

  useEffect(() => {
    if (!fullscreen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setFullscreen(false);
    };
    document.addEventListener("keydown", onKey);
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = prevOverflow;
    };
  }, [fullscreen]);

  const { nodes, edges, linkCount, columnCount } = useMemo(() => {
    if (!report) return { nodes: [] as Node[], edges: [] as Edge[], linkCount: 0, columnCount: 0 };
    const c = readColors();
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

    // One column per topic, so related claims sit together and the map stays compact.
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
          background: c.surface2,
          color: c.text,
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
          const statusColor = claim.quote_verified ? c.ok : c.caution;
          builtNodes.push({
            id: claim.claim_id,
            position: { x: ci * COLUMN_WIDTH, y: 52 + ri * ROW_HEIGHT },
            connectable: false,
            ariaLabel: `Source ${sourceNumber(claim.source_id)}: ${claim.statement}`,
            data: {
              label: (
                <div className="text-left">
                  <div className="text-[11px] font-semibold flex items-center justify-between gap-2">
                    <span style={{ color: c.accent }}>Source {sourceNumber(claim.source_id)}</span>
                    <span style={{ color: statusColor }}>{claim.quote_verified ? "Confirmed" : "Needs check"}</span>
                  </div>
                  <div className="text-xs line-clamp-3 mt-1 leading-snug" style={{ color: c.text }}>
                    {claim.statement}
                  </div>
                </div>
              ),
            },
            style: {
              width: NODE_WIDTH,
              background: c.surface,
              color: c.text,
              border: `1.5px solid ${inConflict ? c.cautionBorder : c.border}`,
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
            ? c.ok
            : edge.relation === "contradicts"
            ? c.caution
            : edge.relation === "supersedes"
            ? c.accent
            : c.muted;
        return {
          id: edge.edge_id,
          source: edge.source_claim_id,
          target: edge.target_claim_id,
          label: EDGE_LABELS[edge.relation] || edge.relation,
          labelStyle: { fill: stroke, fontSize: 10, fontWeight: 700 },
          labelBgStyle: { fill: c.surface, fillOpacity: 0.95 },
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
    // theme/accent are dependencies because colours are read from CSS variables
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [report, theme, accent, filter]);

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

  const fitAll = fullscreen || columnCount <= 1;

  const canvas = (
    <div
      className={`rounded-xl border overflow-hidden ${fullscreen ? "flex-1" : "h-[480px]"}`}
      style={{ background: "var(--bg)", borderColor: "var(--border)" }}
    >
      <ReactFlow
        key={`${fullscreen}-${filter}`}
        nodes={nodes}
        edges={edges}
        // Fitting several topic columns into the narrow side panel makes the cards unreadable,
        // so the panel opens at a legible zoom on the first column and lets people pan.
        fitView={fitAll}
        fitViewOptions={{ padding: 0.15 }}
        defaultViewport={{ x: 16, y: 16, zoom: 0.85 }}
        minZoom={0.2}
        nodesConnectable={false}
        proOptions={{ hideAttribution: false }}
        onNodeClick={(_, node) => {
          const claim = report.evidence_graph.claims.find((cl) => cl.claim_id === node.id);
          if (claim) {
            setFullscreen(false);
            onSelectSource(claim.source_id, claim.claim_id);
          }
        }}
      >
        <Background gap={24} size={1} />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  );

  const toolbar = (
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex gap-1 p-1 rounded-lg border" role="group" aria-label="Filter links" style={{ background: "var(--surface-2)", borderColor: "var(--border)" }}>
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
            onClick={() => setFilter(id)}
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
      <Button
        size="sm"
        variant="ghost"
        icon={fullscreen ? <Minimize2 size={15} aria-hidden="true" /> : <Maximize2 size={15} aria-hidden="true" />}
        onClick={() => setFullscreen((f) => !f)}
      >
        {fullscreen ? "Close" : "Full screen"}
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
    return (
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Evidence map"
        className="fixed inset-0 z-50 p-4 sm:p-6 flex flex-col gap-3 anim-panel"
        style={{ background: "var(--bg)" }}
      >
        <h2 className="text-lg font-bold">Evidence map</h2>
        {toolbar}
        {canvas}
        {footer}
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {toolbar}
      {canvas}
      {footer}
    </div>
  );
}
