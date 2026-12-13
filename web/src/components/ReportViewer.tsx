import { useState } from "react";
import {
  CONFLICT_LABELS,
  STAGE_LABELS,
  TIER_LABELS,
  agreementLabel,
  sourceNumber,
} from "../lib/labels";
import type { ResearchReport, SourceDocument } from "../types";

interface ReportViewerProps {
  report: ResearchReport | null;
  selectedSourceId: string | null;
  onSelectSource: (sourceId: string, highlightClaimId?: string) => void;
  isRunning?: boolean;
  liveTopic?: string;
  liveStage?: string | null;
  liveMessage?: string;
  liveStepCount?: number;
}

function renderProseWithSources(
  text: string,
  onSelectSource: (sourceId: string) => void
) {
  const parts = text.split(/(\[[^\]]+\])/g);
  return parts.map((part, idx) => {
    const bracketMatch = part.match(/^\[([^\]]+)\]$/);
    if (bracketMatch) {
      const inner = bracketMatch[1];
      const sMatches = inner.match(/S\d+/g);
      if (sMatches && sMatches.length > 0) {
        return (
          <span key={idx}>
            {sMatches.map((sid, si) => (
              <button
                key={`${idx}-${si}`}
                type="button"
                onClick={() => onSelectSource(sid)}
                aria-label={`View source ${sourceNumber(sid)}`}
                className="inline-flex items-center justify-center min-w-[24px] h-[22px] px-1.5 mx-0.5 rounded text-xs font-bold border align-baseline tabular-nums"
                style={{
                  background: "var(--accent-soft)",
                  color: "var(--accent-soft-text)",
                  borderColor: "var(--accent-border)",
                }}
              >
                {sourceNumber(sid)}
              </button>
            ))}
          </span>
        );
      }
      if (/^\s*C\d+(\s*,\s*C\d+)*\s*$/.test(inner)) {
        return null;
      }
    }

    const boldParts = part.split(/(\*\*[^*]+\*\*)/g);
    return (
      <span key={idx}>
        {boldParts.map((bp, bi) =>
          bp.startsWith("**") && bp.endsWith("**") ? (
            <strong key={bi} className="font-semibold">
              {bp.slice(2, -2)}
            </strong>
          ) : (
            <span key={bi}>{bp}</span>
          )
        )}
      </span>
    );
  });
}

export function ReportViewer({
  report,
  selectedSourceId,
  onSelectSource,
  isRunning,
  liveTopic,
  liveStage,
  liveMessage,
  liveStepCount = 0,
}: ReportViewerProps) {
  const [openSections, setOpenSections] = useState<Record<string, boolean>>({});

  const toggleSectionSources = (sectionId: string) => {
    setOpenSections((prev) => ({ ...prev, [sectionId]: !prev[sectionId] }));
  };

  if (isRunning) {
    const stageText = (liveStage && STAGE_LABELS[liveStage]) || "Researching";
    return (
      <article
        aria-live="polite"
        className="anim-view relative overflow-hidden max-w-[72ch] rounded-xl border p-6 space-y-3 surface-morph"
        style={{ background: "var(--surface)", borderColor: "var(--border)" }}
      >
        <div
          className="absolute top-0 left-0 right-0 h-[3px] overflow-hidden"
          style={{ background: "var(--surface-2)" }}
          aria-hidden="true"
        >
          <div className="progress-sweep" />
        </div>
        <span
          key={stageText}
          className="anim-panel inline-flex items-center text-xs font-semibold px-2.5 py-1 rounded-md border"
          style={{
            background: "var(--surface-2)",
            color: "var(--text-muted)",
            borderColor: "var(--border)",
          }}
        >
          {stageText}
        </span>
        <h1 className="text-2xl font-bold tracking-tight leading-snug">{liveTopic}</h1>
        <p key={liveMessage} className="anim-panel text-base" style={{ color: "var(--text-muted)" }}>
          {liveMessage || "Gathering sources and checking quotes..."}
        </p>
        <p className="text-sm tabular-nums" style={{ color: "var(--text-muted)" }}>
          {liveStepCount} {liveStepCount === 1 ? "step" : "steps"} completed so far
        </p>
        <div className="pt-2 space-y-3">
          <div className="h-3.5 rounded-md w-11/12 skel-shimmer" />
          <div className="h-3.5 rounded-md w-5/6 skel-shimmer" />
          <div className="h-3.5 rounded-md w-2/3 skel-shimmer" />
        </div>
      </article>
    );
  }

  if (!report) return null;

  const sourceMap = new Map<string, SourceDocument>(report.sources.map((s) => [s.source_id, s]));
  const consensusPct = Math.round(report.overall_consensus * 100);
  const conflicts = report.evidence_graph.conflicts || [];

  return (
    <article key={report.run_id} className="max-w-[72ch] space-y-7">
      <header className="anim-item" style={{ animationDelay: "0ms" }}>
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight leading-tight">{report.topic}</h1>
        <div
          className="mt-3 pb-4 border-b flex flex-wrap gap-x-5 gap-y-1.5 text-sm tabular-nums"
          style={{ color: "var(--text-muted)", borderColor: "var(--border)" }}
        >
          <span>
            <strong style={{ color: "var(--text)" }}>{consensusPct}%</strong> {agreementLabel(consensusPct)}
          </span>
          <span>
            <strong style={{ color: "var(--text)" }}>{report.sources.length}</strong> sources
          </span>
          <span>
            <strong style={{ color: "var(--text)" }}>
              {report.metrics.claims_quote_verified}/{report.metrics.claims_extracted}
            </strong>{" "}
            quotes confirmed
          </span>
          <span>
            <strong style={{ color: "var(--text)" }}>{conflicts.length}</strong>{" "}
            {conflicts.length === 1 ? "disagreement" : "disagreements"}
          </span>
        </div>
      </header>

      {/* Summary */}
      <section
        className="anim-item surface-morph rounded-xl border p-5 space-y-2"
        style={{ background: "var(--surface)", borderColor: "var(--border)", animationDelay: "45ms" }}
      >
        <h2 className="text-base font-bold">Summary</h2>
        <p className="text-base leading-relaxed whitespace-pre-line">
          {renderProseWithSources(report.executive_summary, onSelectSource)}
        </p>
      </section>

      {/* Where sources disagree */}
      {conflicts.length > 0 && (
        <section
          className="anim-item space-y-3"
          style={{ animationDelay: "90ms" }}
          aria-labelledby="disagree-heading"
        >
          <h2 id="disagree-heading" className="text-xl font-bold tracking-tight">
            Where sources disagree
          </h2>
          {conflicts.map((conflict) => (
            <div
              key={conflict.conflict_id}
              className="surface-morph rounded-xl border p-5 space-y-3"
              style={{ background: "var(--surface)", borderColor: "var(--warn-border)" }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-base font-semibold">{conflict.topic}</h3>
                <div className="flex flex-wrap gap-1.5">
                  <span
                    className="text-xs font-semibold px-2.5 py-0.5 rounded-md border"
                    style={{
                      background: "var(--surface-2)",
                      color: "var(--text-muted)",
                      borderColor: "var(--border)",
                    }}
                  >
                    {CONFLICT_LABELS[conflict.conflict_type] || "Disagreement"}
                  </span>
                  <span
                    className="text-xs font-semibold px-2.5 py-0.5 rounded-md border"
                    style={
                      conflict.resolved
                        ? { background: "var(--ok-bg)", color: "var(--ok-text)", borderColor: "var(--ok-border)" }
                        : { background: "var(--warn-bg)", color: "var(--warn-text)", borderColor: "var(--warn-border)" }
                    }
                  >
                    {conflict.resolved ? "Resolved" : "Still open"}
                  </span>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
                <div className="rounded-lg border p-3" style={{ background: "var(--bg)", borderColor: "var(--border)" }}>
                  <p className="text-xs font-semibold mb-1" style={{ color: "var(--text-muted)" }}>
                    One view
                  </p>
                  <p>{conflict.side_a_summary}</p>
                </div>
                <div className="rounded-lg border p-3" style={{ background: "var(--bg)", borderColor: "var(--border)" }}>
                  <p className="text-xs font-semibold mb-1" style={{ color: "var(--text-muted)" }}>
                    Another view
                  </p>
                  <p>{conflict.side_b_summary}</p>
                </div>
              </div>

              <p className="text-sm leading-relaxed" style={{ color: "var(--text-muted)" }}>
                {conflict.explanation}
              </p>

              {conflict.resolution_verdict && (
                <div
                  className="rounded-lg border px-3.5 py-2.5 text-sm"
                  style={{ background: "var(--ok-bg)", color: "var(--ok-text)", borderColor: "var(--ok-border)" }}
                >
                  <strong>Takeaway:</strong> {conflict.resolution_verdict}
                </div>
              )}
            </div>
          ))}
        </section>
      )}

      {/* Report Sections */}
      <div className="space-y-8">
        {report.sections.map((sec, idx) => {
          const secPct = Math.round(sec.consensus_score * 100);
          const validSources = sec.source_ids
            .map((sid) => sourceMap.get(sid))
            .filter((s): s is SourceDocument => Boolean(s));
          const isOpen = Boolean(openSections[sec.section_id]);

          return (
            <section
              key={sec.section_id}
              className="anim-item space-y-3"
              style={{ animationDelay: `${Math.min(220, 120 + idx * 45)}ms` }}
            >
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-xl font-bold tracking-tight">{sec.heading}</h2>
                <span
                  className="text-xs font-semibold px-2.5 py-0.5 rounded-md border"
                  style={
                    sec.contested
                      ? { background: "var(--warn-bg)", color: "var(--warn-text)", borderColor: "var(--warn-border)" }
                      : { background: "var(--ok-bg)", color: "var(--ok-text)", borderColor: "var(--ok-border)" }
                  }
                >
                  {sec.contested ? "Mixed views" : `${secPct}% agreement`}
                </span>
              </div>

              <p className="text-base leading-relaxed whitespace-pre-line">
                {renderProseWithSources(sec.content_markdown, onSelectSource)}
              </p>

              {validSources.length > 0 && (
                <div className="pt-2 border-t" style={{ borderColor: "var(--border)" }}>
                  <button
                    type="button"
                    aria-expanded={isOpen}
                    onClick={() => toggleSectionSources(sec.section_id)}
                    className="min-h-[44px] inline-flex items-center gap-2 text-sm font-semibold py-1"
                    style={{ color: "var(--text-muted)" }}
                  >
                    <span
                      aria-hidden="true"
                      className="inline-block transition-transform duration-200"
                      style={{ transform: isOpen ? "rotate(90deg)" : "rotate(0deg)" }}
                    >
                      &#9656;
                    </span>
                    <span>Sources used here ({validSources.length})</span>
                  </button>

                  <div className={`collapse-grid ${isOpen ? "is-open" : ""}`}>
                    <div className="overflow-hidden">
                      <div className="pt-2 pb-1 flex flex-wrap gap-2">
                        {validSources.map((src) => {
                          const active = selectedSourceId === src.source_id;
                          return (
                            <button
                              key={src.source_id}
                              type="button"
                              tabIndex={isOpen ? 0 : -1}
                              aria-pressed={active}
                              onClick={() => onSelectSource(src.source_id)}
                              className="text-left min-h-[44px] px-3 py-2 rounded-lg border text-sm btn-press"
                              style={
                                active
                                  ? {
                                      background: "var(--accent-soft)",
                                      color: "var(--accent-soft-text)",
                                      borderColor: "var(--accent)",
                                    }
                                  : {
                                      background: "var(--surface)",
                                      color: "var(--text)",
                                      borderColor: "var(--border)",
                                    }
                              }
                            >
                              <div>
                                <strong>[{sourceNumber(src.source_id)}]</strong> {src.title}
                              </div>
                              <div className="text-xs mt-0.5" style={{ color: "var(--text-muted)" }}>
                                {src.domain} · {TIER_LABELS[src.authority_tier] || "Web article"}
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </section>
          );
        })}
      </div>
    </article>
  );
}
