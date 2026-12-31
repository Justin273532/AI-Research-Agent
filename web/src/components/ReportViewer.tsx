import { useState } from "react";
import {
  CheckCircle2,
  ChevronRight,
  Download,
  Info,
  Link2,
  Printer,
  RotateCcw,
  TriangleAlert,
} from "lucide-react";
import {
  EVIDENCE_HELP,
  conflictSideSources,
  overallEvidence,
  sectionEvidence,
} from "../lib/evidence";
import {
  CONFLICT_HELP,
  CONFLICT_LABELS,
  TIER_LABELS,
  depthLabel,
  formatDateShort,
  formatDuration,
  formatSourceDate,
  pluralize,
  safeHttpUrl,
  sourceNumber,
} from "../lib/labels";
import {
  buildExportableMarkdown,
  createReportSectionDisclosureState,
  getDemoFixtureNotice,
  isDemoFixtureReport,
  isLegacyDemoFixtureReport,
  resolveReportOpenSections,
  toggleReportSectionDisclosure,
} from "../lib/report-layout";
import type { ConflictDossier, ResearchReport, SourceDocument } from "../types";
import { CitedMarkdown } from "./CitedMarkdown";
import { Badge, Button, Card } from "./ui";

interface ReportViewerProps {
  report: ResearchReport;
  selectedSourceId: string | null;
  onOpenSource: (sourceId: string, claimId?: string) => void;
  onRerun: (topic: string, depth: string) => void;
  onToast: (message: string) => void;
}

function slugify(text: string): string {
  return (
    text
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 60) || "report"
  );
}

function downloadMarkdown(report: ResearchReport) {
  const blob = new Blob([buildExportableMarkdown(report)], {
    type: "text/markdown;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${slugify(report.topic)}.md`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

function SourceButton({
  source,
  active,
  onClick,
  focusable = true,
}: {
  source: SourceDocument;
  active: boolean;
  onClick: () => void;
  focusable?: boolean;
}) {
  return (
    <button
      type="button"
      disabled={!focusable}
      tabIndex={focusable ? 0 : -1}
      aria-pressed={active}
      onClick={onClick}
      className="text-left min-h-[44px] px-3 py-2 rounded-lg border text-sm btn-press max-w-full"
      style={
        active
          ? { background: "var(--accent-soft)", color: "var(--accent-soft-text)", borderColor: "var(--accent)" }
          : { background: "var(--surface)", color: "var(--text)", borderColor: "var(--border)" }
      }
    >
      <span className="block line-clamp-1">
        <strong className="tabular-nums">[{sourceNumber(source.source_id)}]</strong> {source.title}
      </span>
      <span className="block text-xs mt-0.5" style={{ color: "var(--text-muted)" }}>
        {source.domain} · {TIER_LABELS[source.authority_tier] || "Web article"}
        {formatSourceDate(source.published_date, source.date_provenance)
          ? ` · ${formatSourceDate(source.published_date, source.date_provenance)}`
          : ""}
      </span>
    </button>
  );
}

function ConflictCard({
  report,
  conflict,
  onOpenSource,
}: {
  report: ResearchReport;
  conflict: ConflictDossier;
  onOpenSource: (sourceId: string, claimId?: string) => void;
}) {
  const sides = [
    { label: "One view", summary: conflict.side_a_summary, claimIds: conflict.claim_a_ids },
    { label: "Another view", summary: conflict.side_b_summary, claimIds: conflict.claim_b_ids },
  ];
  const claimsById = new Map(report.evidence_graph.claims.map((c) => [c.claim_id, c]));

  return (
    <div
      className="surface-morph rounded-xl border p-5 space-y-4 min-w-0 print-break-avoid"
      style={{
        background: "var(--surface)",
        borderColor: conflict.resolved ? "var(--border)" : "var(--caution-border)",
        borderLeftWidth: 4,
        borderLeftColor: conflict.resolved ? "var(--ok-border)" : "var(--caution-border)",
      }}
    >
      <div className="space-y-2">
        <div className="flex flex-wrap gap-1.5">
          {conflict.resolved ? (
            <Badge tone="ok" icon={<CheckCircle2 size={12} aria-hidden="true" />}>
              Resolved
            </Badge>
          ) : (
            <Badge tone="caution" icon={<TriangleAlert size={12} aria-hidden="true" />}>
              Still open
            </Badge>
          )}
          <Badge tone="neutral" title={CONFLICT_HELP[conflict.conflict_type]}>
            {CONFLICT_LABELS[conflict.conflict_type] || "Disagreement"}
          </Badge>
        </div>
        <h3 className="text-base font-semibold leading-snug" style={{ overflowWrap: "anywhere" }}>
          {conflict.topic}
        </h3>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-sm">
        {sides.map((side) => {
          const sourceIds = conflictSideSources(report, side.claimIds);
          return (
            <div
              key={side.label}
              className="rounded-lg border p-3 flex flex-col gap-2 min-w-0"
              style={{ background: "var(--bg)", borderColor: "var(--border)" }}
            >
              <p className="text-xs font-semibold" style={{ color: "var(--text-muted)" }}>
                {side.label}
              </p>
              <p className="leading-relaxed" style={{ overflowWrap: "anywhere" }}>
                {side.summary}
              </p>
              {sourceIds.length > 0 && (
                <div className="flex flex-wrap gap-1.5 mt-auto pt-1">
                  {sourceIds.map((sid) => {
                    const claimId = side.claimIds.find((cid) => claimsById.get(cid)?.source_id === sid);
                    const src = report.sources.find((s) => s.source_id === sid);
                    return (
                      <button
                        key={sid}
                        type="button"
                        onClick={() => onOpenSource(sid, claimId)}
                        className="inline-flex items-center gap-1 min-h-[32px] max-w-full px-2.5 rounded-md border text-xs font-semibold btn-press"
                        style={{ background: "var(--surface)", borderColor: "var(--border-strong)", color: "var(--text)" }}
                        title={src?.title}
                      >
                        <span className="shrink-0">Source {sourceNumber(sid)}</span>
                        {src && (
                          <span className="font-normal truncate" style={{ color: "var(--text-muted)" }}>
                            · {src.domain}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {conflict.explanation && (
        <p
          className="text-sm leading-relaxed min-w-0"
          style={{ color: "var(--text-muted)", overflowWrap: "anywhere" }}
        >
          <strong style={{ color: "var(--text)" }}>Why they differ: </strong>
          {conflict.explanation}
        </p>
      )}

      {conflict.resolution_verdict && (
        <div
          className="rounded-lg border px-3.5 py-2.5 text-sm min-w-0"
          style={{
            background: "var(--ok-bg)",
            color: "var(--ok-text)",
            borderColor: "var(--ok-border)",
            overflowWrap: "anywhere",
          }}
        >
          <strong>Takeaway:</strong> {conflict.resolution_verdict}
        </div>
      )}
    </div>
  );
}

export function ReportViewer({ report, selectedSourceId, onOpenSource, onRerun, onToast }: ReportViewerProps) {
  const [sectionState, setSectionState] = useState(() => createReportSectionDisclosureState(report.run_id));
  if (sectionState.runId !== report.run_id) {
    setSectionState(createReportSectionDisclosureState(report.run_id));
  }
  const openSections = resolveReportOpenSections(sectionState, report.run_id);
  const sourceMap = new Map<string, SourceDocument>(report.sources.map((s) => [s.source_id, s]));
  const conflicts = report.evidence_graph.conflicts || [];
  const openConflicts = conflicts.filter((k) => !k.resolved).length;
  const overall = overallEvidence(report);
  const m = report.metrics;
  const isDemoFixture = isDemoFixtureReport(report);
  const isLegacyDemo = isLegacyDemoFixtureReport(report);
  const demoDateLabel = report.fixture_as_of_date ? formatDateShort(report.fixture_as_of_date) : null;
  const demoNoticeText = getDemoFixtureNotice(report);

  return (
    <article key={report.run_id} className="min-w-0 w-full max-w-[72ch] space-y-8" aria-labelledby="report-title">
      <header className="anim-item space-y-4 min-w-0">
        <p className="text-xs font-semibold uppercase tracking-wide break-words" style={{ color: "var(--text-subtle)" }}>
          {isDemoFixture ? (isLegacyDemo ? "Legacy example fixture" : "Example fixture") : "Research report"} ·{" "}
          {formatDateShort(report.created_at)} · {depthLabel(report.depth)}
        </p>
        <h1 id="report-title" className="text-2xl sm:text-3xl font-bold tracking-tight leading-tight break-words">
          {report.topic}
        </h1>

        {isDemoFixture && (
          <div
            role="note"
            aria-label="Example fixture provenance"
            className="rounded-xl border px-4 py-3 text-sm space-y-1.5"
            style={{
              background: "var(--caution-bg)",
              borderColor: "var(--caution-border)",
              color: "var(--caution-text)",
            }}
          >
            <div className="flex flex-wrap items-center gap-1.5">
              <Badge tone="caution">
                {isLegacyDemo ? "Legacy synthetic example fixture" : "Synthetic example fixture"}
              </Badge>
              {report.fixture_version && <Badge tone="neutral">{report.fixture_version}</Badge>}
              {demoDateLabel && <Badge tone="neutral">Snapshot as of {demoDateLabel}</Badge>}
            </div>
            <p className="text-xs leading-relaxed break-words">{demoNoticeText}</p>
          </div>
        )}

        <div
          className="rounded-xl border p-4 flex flex-col sm:flex-row sm:items-center gap-3 sm:gap-5"
          style={{ background: "var(--surface)", borderColor: "var(--border)" }}
        >
          <div className="space-y-1 min-w-0">
            <Badge tone={overall.tone} className="text-sm px-2.5 py-1">
              {overall.label}
            </Badge>
            <p className="text-xs break-words" style={{ color: "var(--text-muted)" }}>
              {overall.reason}
            </p>
          </div>
          <dl className="grid grid-cols-2 min-[380px]:grid-cols-3 gap-3 sm:gap-4 text-sm sm:ml-auto shrink-0 tabular-nums">
            <div>
              <dt className="text-xs" style={{ color: "var(--text-muted)" }}>Sources</dt>
              <dd className="font-bold text-base">{report.sources.length}</dd>
            </div>
            <div>
              <dt className="text-xs" style={{ color: "var(--text-muted)" }}>Quotes confirmed</dt>
              <dd className="font-bold text-base">
                {m.claims_quote_verified}/{m.claims_extracted}
              </dd>
            </div>
            <div>
              <dt className="text-xs" style={{ color: "var(--text-muted)" }}>Disagreements</dt>
              <dd className="font-bold text-base">
                {conflicts.length}
                {conflicts.length > 0 && (
                  <span className="text-xs font-normal ml-1" style={{ color: "var(--text-muted)" }}>
                    ({openConflicts} open)
                  </span>
                )}
              </dd>
            </div>
          </dl>
        </div>

        <div className="print-hidden flex flex-wrap items-center gap-2">
          <Button size="sm" icon={<Download size={15} aria-hidden="true" />} onClick={() => downloadMarkdown(report)}>
            Markdown
          </Button>
          <Button size="sm" icon={<Printer size={15} aria-hidden="true" />} onClick={() => window.print()}>
            Print / PDF
          </Button>
          <Button
            size="sm"
            icon={<Link2 size={15} aria-hidden="true" />}
            onClick={async () => onToast((await copyText(window.location.href)) ? "Link copied" : "Couldn't copy the link")}
          >
            Copy link
          </Button>
          <Button
            size="sm"
            variant="ghost"
            icon={<RotateCcw size={15} aria-hidden="true" />}
            onClick={() => onRerun(report.topic, report.depth)}
          >
            Research again
          </Button>
        </div>

        <details className="print-hidden group text-sm">
          <summary
            className="inline-flex items-center gap-1.5 min-h-[36px] font-medium list-none [&::-webkit-details-marker]:hidden"
            style={{ color: "var(--text-muted)" }}
          >
            <Info size={15} aria-hidden="true" />
            How to read this report
            <ChevronRight size={14} className="transition-transform group-open:rotate-90" aria-hidden="true" />
          </summary>
          <div
            className="mt-2 rounded-xl border p-4 space-y-3 anim-panel"
            style={{ background: "var(--surface)", borderColor: "var(--border)" }}
          >
            <p style={{ color: "var(--text-muted)" }}>
              Numbered chips like <span className="cite-chip" aria-hidden="true">1</span> are citations. Select one to see
              the exact quote behind the sentence and whether that quote was found on the original page.
            </p>
            <ul className="grid sm:grid-cols-2 gap-2">
              {EVIDENCE_HELP.map((h) => (
                <li key={h.label} className="flex items-start gap-2">
                  <Badge tone={h.tone}>{h.label}</Badge>
                  <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                    {h.text}
                  </span>
                </li>
              ))}
            </ul>
          </div>
        </details>
      </header>

      {/* Summary */}
      <Card as="section" className="anim-item p-5 space-y-2 min-w-0 print-break-avoid">
        <h2 className="text-base font-bold">Summary</h2>
        <CitedMarkdown
          text={report.executive_summary}
          report={report}
          blockKey="summary"
          onOpenSource={onOpenSource}
        />
      </Card>

      {/* Disagreements */}
      {conflicts.length > 0 && (
        <section className="anim-item space-y-3" aria-labelledby="disagree-heading">
          <div>
            <h2 id="disagree-heading" className="text-xl font-bold tracking-tight">
              Where sources disagree
            </h2>
            <p className="text-sm mt-1" style={{ color: "var(--text-muted)" }}>
              {openConflicts > 0
                ? `${pluralize(openConflicts, "question")} still open. Both sides are shown with their sources.`
                : "These disagreements were checked and resolved with additional sources."}
            </p>
          </div>
          {conflicts.map((conflict) => (
            <ConflictCard key={conflict.conflict_id} report={report} conflict={conflict} onOpenSource={onOpenSource} />
          ))}
        </section>
      )}

      {/* Sections */}
      <div className="space-y-10">
        {report.sections.map((sec, idx) => {
          const evidence = sectionEvidence(report, sec);
          const validSources = sec.source_ids
            .map((sid) => sourceMap.get(sid))
            .filter((s): s is SourceDocument => Boolean(s));
          const isOpen = Boolean(openSections[sec.section_id]);

          return (
            <section
              key={sec.section_id}
              className="anim-item space-y-3 min-w-0"
              style={{ animationDelay: `${Math.min(220, 60 + idx * 45)}ms` }}
              aria-labelledby={`${sec.section_id}-heading`}
            >
              <div className="space-y-1.5 min-w-0">
                <h2 id={`${sec.section_id}-heading`} className="text-xl font-bold tracking-tight leading-snug break-words">
                  {sec.heading}
                </h2>
                <div className="flex flex-wrap items-center gap-2">
                  <Badge tone={evidence.tone}>{evidence.label}</Badge>
                  <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                    {evidence.reason}
                  </span>
                </div>
              </div>

              <CitedMarkdown
                text={sec.content_markdown}
                report={report}
                blockKey={sec.section_id}
                sectionClaimIds={sec.claim_ids}
                onOpenSource={onOpenSource}
              />

              {validSources.length > 0 && (
                <div className="pt-2 border-t print-hidden" style={{ borderColor: "var(--border)" }}>
                  <button
                    type="button"
                    aria-expanded={isOpen}
                    aria-controls={`${sec.section_id}-sources`}
                    onClick={() =>
                      setSectionState((prev) => toggleReportSectionDisclosure(prev, report.run_id, sec.section_id))
                    }
                    className="min-h-[44px] inline-flex items-center gap-2 text-sm font-semibold py-1"
                    style={{ color: "var(--text-muted)" }}
                  >
                    <ChevronRight
                      size={15}
                      aria-hidden="true"
                      className="transition-transform duration-200"
                      style={{ transform: isOpen ? "rotate(90deg)" : "none" }}
                    />
                    Sources used here ({validSources.length})
                  </button>
                  <div id={`${sec.section_id}-sources`} className={`collapse-grid ${isOpen ? "is-open" : ""}`}>
                    <div className="overflow-hidden">
                      <div className="pt-2 pb-1 flex flex-col gap-2" aria-hidden={!isOpen}>
                        {validSources.map((src) => (
                          <SourceButton
                            key={src.source_id}
                            source={src}
                            active={selectedSourceId === src.source_id}
                            focusable={isOpen}
                            onClick={() => onOpenSource(src.source_id)}
                          />
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </section>
          );
        })}
      </div>

      {/* Sources list for print, where the side panel is hidden */}
      <section className="hidden print:block space-y-2">
        <h2 className="text-xl font-bold">Sources</h2>
        <ol className="list-decimal pl-5 space-y-1 text-sm">
          {report.sources.map((s) => {
            const href = safeHttpUrl(s.url);
            const fallbackLabel = (s.url || "").trim();
            const dateLabel = formatSourceDate(s.published_date, s.date_provenance);
            return (
              <li key={s.source_id} className="break-words">
                {s.title} — {s.domain}
                {dateLabel ? `, ${dateLabel}` : ""}
                {href ? (
                  <>
                    {" "}
                    <a
                      href={href}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="no-print-url break-all"
                    >
                      {href}
                    </a>
                  </>
                ) : fallbackLabel ? (
                  <>
                    {" "}
                    <span className="break-all">{fallbackLabel}</span>
                  </>
                ) : null}
              </li>
            );
          })}
        </ol>
      </section>

      <details className="print-hidden text-sm">
        <summary className="min-h-[36px] inline-flex items-center font-medium" style={{ color: "var(--text-muted)" }}>
          Run details
        </summary>
        <dl
          className="mt-2 grid grid-cols-2 sm:grid-cols-3 gap-3 rounded-xl border p-4 tabular-nums"
          style={{ background: "var(--surface)", borderColor: "var(--border)" }}
        >
          {[
            ["Time taken", formatDuration(m.total_duration_ms)],
            ["AI calls", String(m.llm_calls)],
            ["Tokens", `${(m.total_input_tokens + m.total_output_tokens).toLocaleString()}`],
            ["Searches", `${m.search_queries_total} (${m.search_cache_hits} reused)`],
            ["Pages reused", String(m.page_cache_hits)],
            ["Run ID", report.run_id],
          ].map(([k, v]) => (
            <div key={k}>
              <dt className="text-xs" style={{ color: "var(--text-muted)" }}>{k}</dt>
              <dd className="font-semibold break-all">{v}</dd>
            </div>
          ))}
          {m.providers_used.length > 0 && (
            <div className="col-span-2 sm:col-span-3">
              <dt className="text-xs" style={{ color: "var(--text-muted)" }}>
                {isDemoFixture ? "Example model labels (synthetic)" : "Models"}
              </dt>
              <dd className="font-semibold break-words">{m.providers_used.join(", ")}</dd>
            </div>
          )}
        </dl>
      </details>
    </article>
  );
}
