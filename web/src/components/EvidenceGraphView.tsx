import { useMemo } from "react";
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
} from "@xyflow/react";
import { sourceNumber, type AccentColor, type ThemeMode } from "../lib/labels";
import type { ResearchReport } from "../types";

interface EvidenceGraphViewProps {
  report: ResearchReport | null;
  theme: ThemeMode;
  accent: AccentColor;
  onSelectSource: (sourceId: string, highlightClaimId?: string) => void;
}

const EDGE_LABELS: Record<string, string> = {
  supports: "Agrees",
  contradicts: "Disagrees",
  supersedes: "Updates",
  nuances: "Adds detail",
};

export function EvidenceGraphView({ report, theme, accent, onSelectSource }: EvidenceGraphViewProps) {
  const { nodes, edges } = useMemo(() => {
    if (!report) return { nodes: [] as Node[], edges: [] as Edge[] };

    const styles = getComputedStyle(document.documentElement);
    const cSurface = styles.getPropertyValue("--surface").trim() || "#FFFFFF";
    const cBorder = styles.getPropertyValue("--border-strong").trim() || "#C9C4BB";
    const cText = styles.getPropertyValue("--text").trim() || "#18181B";
    const cMuted = styles.getPropertyValue("--text-muted").trim() || "#52525B";
    const cAccent = styles.getPropertyValue("--accent").trim() || "#1D4ED8";
    const cOk = styles.getPropertyValue("--ok-text").trim() || "#166534";
    const cWarn = styles.getPropertyValue("--warn-text").trim() || "#991B1B";

    const builtNodes: Node[] = [];
    const builtEdges: Edge[] = [];

    report.sources.forEach((src, i) => {
      builtNodes.push({
        id: src.source_id,
        position: { x: i * 220, y: 16 },
        data: {
          label: (
            <div className="text-left">
              <div className="text-xs font-bold" style={{ color: cAccent }}>
                Source {sourceNumber(src.source_id)}
              </div>
              <div className="text-xs font-medium line-clamp-2 mt-0.5" style={{ color: cText }}>
                {src.title}
              </div>
              <div className="text-[11px] mt-1" style={{ color: cMuted }}>
                {src.domain}
              </div>
            </div>
          ),
        },
        style: {
          width: 195,
          background: cSurface,
          color: cText,
          border: `1.5px solid ${cAccent}`,
          borderRadius: 10,
          padding: 10,
        },
      });
    });

    report.evidence_graph.claims.forEach((claim, i) => {
      const col = i % 2;
      const row = Math.floor(i / 2);
      const border = claim.quote_verified ? cOk : cWarn;

      builtNodes.push({
        id: claim.claim_id,
        position: { x: col * 260, y: 165 + row * 140 },
        data: {
          label: (
            <div className="text-left">
              <div className="text-[11px] font-semibold" style={{ color: border }}>
                {claim.quote_verified ? "Confirmed" : "Needs check"} · Source {sourceNumber(claim.source_id)}
              </div>
              <div className="text-xs line-clamp-3 mt-1 leading-snug" style={{ color: cText }}>
                {claim.statement}
              </div>
            </div>
          ),
        },
        style: {
          width: 230,
          background: cSurface,
          color: cText,
          border: `1.5px solid ${border}`,
          borderRadius: 10,
          padding: 10,
        },
      });

      builtEdges.push({
        id: `src-${claim.source_id}-${claim.claim_id}`,
        source: claim.source_id,
        target: claim.claim_id,
        style: { stroke: cBorder, strokeWidth: 1.2 },
        markerEnd: { type: MarkerType.ArrowClosed, color: cBorder },
      });
    });

    report.evidence_graph.edges.forEach((edge) => {
      const stroke =
        edge.relation === "supports"
          ? cOk
          : edge.relation === "contradicts"
          ? cWarn
          : edge.relation === "supersedes"
          ? cAccent
          : cMuted;

      builtEdges.push({
        id: edge.edge_id,
        source: edge.source_claim_id,
        target: edge.target_claim_id,
        label: EDGE_LABELS[edge.relation] || edge.relation,
        labelStyle: { fill: stroke, fontSize: 10, fontWeight: 600 },
        labelBgStyle: { fill: cSurface, fillOpacity: 0.95 },
        style: {
          stroke,
          strokeWidth: edge.relation === "contradicts" ? 2.4 : 1.8,
          strokeDasharray: edge.relation === "contradicts" ? "5 4" : undefined,
        },
        markerEnd: { type: MarkerType.ArrowClosed, color: stroke },
      });
    });

    return { nodes: builtNodes, edges: builtEdges };
  }, [report, theme, accent]);

  if (!report) {
    return (
      <div
        className="rounded-xl border p-6 text-center text-sm"
        style={{ background: "var(--bg)", borderColor: "var(--border)", color: "var(--text-muted)" }}
      >
        The source map will appear once a report loads.
      </div>
    );
  }

  return (
    <div className="space-y-2">
      <p className="text-xs" style={{ color: "var(--text-muted)" }}>
        Click any card to read its source and highlighted quote.
      </p>
      <div
        className="h-[460px] rounded-xl border overflow-hidden"
        style={{ background: "var(--bg)", borderColor: "var(--border)" }}
      >
        <ReactFlow
          nodes={nodes}
          edges={edges}
          fitView
          onNodeClick={(_, node) => {
            if (node.id.startsWith("S")) {
              onSelectSource(node.id);
            } else {
              const claim = report.evidence_graph.claims.find((c) => c.claim_id === node.id);
              if (claim) onSelectSource(claim.source_id, claim.claim_id);
            }
          }}
        >
          <Background gap={24} size={1} />
          <Controls />
        </ReactFlow>
      </div>
    </div>
  );
}
