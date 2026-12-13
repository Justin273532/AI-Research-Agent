import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, CheckCircle2, ChevronLeft, ChevronRight, ExternalLink, TriangleAlert } from "lucide-react";
import { locateQuotes } from "../lib/evidence";
import {
  TIER_LABELS,
  TIER_ORDER,
  formatDateShort,
  pluralize,
  safeHttpUrl,
  sourceNumber,
} from "../lib/labels";
import type { AtomicClaim, ResearchReport, SourceDocument } from "../types";
import { Badge, Button } from "./ui";

interface SourceDrawerProps {
  report: ResearchReport | null;
  selectedSourceId: string | null;
  selectedClaimId: string | null;
  onSelect: (sourceId: string | null, claimId?: string | null) => void;
}

function claimStats(report: ResearchReport, sourceId: string) {
  const claims = report.evidence_graph.claims.filter((c) => c.source_id === sourceId);
  return { total: claims.length, verified: claims.filter((c) => c.quote_verified).length };
}

function SourceList({
  report,
  onSelect,
}: {
  report: ResearchReport;
  onSelect: (sourceId: string) => void;
}) {
  const tiersPresent = TIER_ORDER.filter((t) => report.sources.some((s) => s.authority_tier === t));
  const [tier, setTier] = useState<string>("all");
  const visible = tier === "all" ? report.sources : report.sources.filter((s) => s.authority_tier === tier);

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">{pluralize(report.sources.length, "source")}</h2>
        {tiersPresent.length > 1 && (
          <label className="text-xs inline-flex items-center gap-1.5" style={{ color: "var(--text-muted)" }}>
            <span className="sr-only sm:not-sr-only">Show</span>
            <select
              value={tier}
              onChange={(e) => setTier(e.target.value)}
              className="min-h-[34px] px-2 rounded-lg border text-xs"
              style={{ background: "var(--surface)", borderColor: "var(--border-strong)", color: "var(--text)" }}
            >
              <option value="all">All types</option>
              {tiersPresent.map((t) => (
                <option key={t} value={t}>
                  {TIER_LABELS[t]}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      <ul className="space-y-2">
        {visible.map((s) => {
          const stats = claimStats(report, s.source_id);
          return (
            <li key={s.source_id}>
              <button
                type="button"
                onClick={() => onSelect(s.source_id)}
                className="w-full text-left rounded-lg border p-3 flex gap-3 card-lift-target btn-press"
                style={{ background: "var(--bg)", borderColor: "var(--border)" }}
              >
                <span
                  className="shrink-0 w-7 h-7 rounded-md inline-flex items-center justify-center text-xs font-bold tabular-nums"
                  style={{ background: "var(--accent-soft)", color: "var(--accent-soft-text)" }}
                  aria-hidden="true"
                >
                  {sourceNumber(s.source_id)}
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block text-sm font-semibold leading-snug line-clamp-2">{s.title}</span>
                  <span className="block text-xs mt-1" style={{ color: "var(--text-muted)" }}>
                    {s.domain} · {TIER_LABELS[s.authority_tier] || "Web article"}
                    {s.published_date ? ` · ${formatDateShort(s.published_date)}` : ""}
                  </span>
                  <span className="block text-xs mt-1" style={{ color: stats.total ? "var(--text-muted)" : "var(--text-subtle)" }}>
                    {stats.total
                      ? `${pluralize(stats.total, "point")} · ${stats.verified} confirmed`
                      : "No points extracted"}
                  </span>
                </span>
                <ChevronRight size={16} className="shrink-0 self-center" style={{ color: "var(--text-subtle)" }} aria-hidden="true" />
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function HighlightedText({
  text,
  claims,
  activeClaimId,
  onSelectClaim,
}: {
  text: string;
  claims: AtomicClaim[];
  activeClaimId: string | null;
  onSelectClaim: (claimId: string) => void;
}) {
  const highlights = useMemo(() => locateQuotes(text, claims), [text, claims]);
  const parts: ReactNode[] = [];
  let cursor = 0;
  highlights.forEach((h, i) => {
    if (h.start > cursor) parts.push(<span key={`t${i}`}>{text.slice(cursor, h.start)}</span>);
    parts.push(
      <mark
        key={`m${i}`}
        data-claim-id={h.claimId}
        className={`quote-mark ${h.verified ? "" : "is-unverified"} ${h.claimId === activeClaimId ? "is-active" : ""}`}
        onClick={() => onSelectClaim(h.claimId)}
      >
        {text.slice(h.start, h.end)}
      </mark>
    );
    cursor = h.end;
  });
  if (cursor < text.length) parts.push(<span key="tail">{text.slice(cursor)}</span>);
  return <>{parts}</>;
}

function SourceReader({
  report,
  source,
  selectedClaimId,
  onSelect,
}: {
  report: ResearchReport;
  source: SourceDocument;
  selectedClaimId: string | null;
  onSelect: (sourceId: string | null, claimId?: string | null) => void;
}) {
  const textRef = useRef<HTMLDivElement | null>(null);
  const topRef = useRef<HTMLDivElement | null>(null);
  const claims = useMemo(
    () => report.evidence_graph.claims.filter((c) => c.source_id === source.source_id),
    [report, source.source_id]
  );
  const href = safeHttpUrl(source.url);
  const idx = report.sources.findIndex((s) => s.source_id === source.source_id);
  const prev = idx > 0 ? report.sources[idx - 1] : null;
  const next = idx < report.sources.length - 1 ? report.sources[idx + 1] : null;
  const fullText = source.full_text || source.excerpt || "";

  // Bring the selected quote into view; otherwise start at the top of the source
  useEffect(() => {
    const target = selectedClaimId
      ? textRef.current?.querySelector(`mark[data-claim-id="${CSS.escape(selectedClaimId)}"]`)
      : null;
    if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
    else topRef.current?.scrollIntoView({ block: "nearest" });
  }, [source.source_id, selectedClaimId]);

  const located = useMemo(() => new Set(locateQuotes(fullText, claims).map((h) => h.claimId)), [fullText, claims]);

  return (
    <div className="space-y-4 anim-panel" ref={topRef}>
      <div className="flex items-center justify-between gap-2">
        <Button size="sm" variant="ghost" icon={<ArrowLeft size={15} aria-hidden="true" />} onClick={() => onSelect(null)}>
          All sources
        </Button>
        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={!prev}
            onClick={() => prev && onSelect(prev.source_id)}
            aria-label="Previous source"
            className="w-9 h-9 inline-flex items-center justify-center rounded-lg border btn-press"
            style={{ borderColor: "var(--border)", color: "var(--text)" }}
          >
            <ChevronLeft size={16} />
          </button>
          <span className="text-xs tabular-nums px-1" style={{ color: "var(--text-muted)" }}>
            {idx + 1} / {report.sources.length}
          </span>
          <button
            type="button"
            disabled={!next}
            onClick={() => next && onSelect(next.source_id)}
            aria-label="Next source"
            className="w-9 h-9 inline-flex items-center justify-center rounded-lg border btn-press"
            style={{ borderColor: "var(--border)", color: "var(--text)" }}
          >
            <ChevronRight size={16} />
          </button>
        </div>
      </div>

      <div className="rounded-xl border p-4 space-y-2" style={{ background: "var(--bg)", borderColor: "var(--border)" }}>
        <p className="text-xs font-semibold" style={{ color: "var(--text-muted)" }}>
          Source {sourceNumber(source.source_id)}
        </p>
        <h2 className="text-base font-semibold leading-snug">{source.title}</h2>
        <div className="flex flex-wrap gap-1.5">
          <Badge tone="neutral">{TIER_LABELS[source.authority_tier] || "Web article"}</Badge>
          {source.published_date && <Badge tone="neutral">{formatDateShort(source.published_date)}</Badge>}
          {source.from_cache && <Badge tone="neutral">Saved copy</Badge>}
        </div>
        <p className="text-xs" style={{ color: "var(--text-muted)" }}>
          {source.domain} · {source.word_count.toLocaleString()} words · via {source.provider}
        </p>
        {href && (
          <a
            href={href}
            target="_blank"
            rel="noopener noreferrer"
            className="no-print-url inline-flex items-center gap-1.5 text-sm font-semibold underline underline-offset-4"
            style={{ color: "var(--accent)" }}
          >
            Open original page <ExternalLink size={14} aria-hidden="true" />
          </a>
        )}
      </div>

      {claims.length > 0 && (
        <div className="space-y-2">
          <h3 className="text-sm font-semibold">Key points from this source</h3>
          <ul className="space-y-2">
            {claims.map((claim) => {
              const active = claim.claim_id === selectedClaimId;
              return (
                <li key={claim.claim_id}>
                  <button
                    type="button"
                    aria-pressed={active}
                    onClick={() => onSelect(source.source_id, active ? null : claim.claim_id)}
                    className="w-full text-left rounded-lg border p-3 text-sm space-y-1.5 btn-press"
                    style={
                      active
                        ? { background: "var(--accent-soft)", borderColor: "var(--accent)" }
                        : { background: "var(--bg)", borderColor: "var(--border)" }
                    }
                  >
                    <span className="flex flex-wrap items-center gap-1.5">
                      {claim.quote_verified ? (
                        <Badge tone="ok" icon={<CheckCircle2 size={12} aria-hidden="true" />}>
                          Quote confirmed
                        </Badge>
                      ) : (
                        <Badge tone="caution" icon={<TriangleAlert size={12} aria-hidden="true" />}>
                          Needs checking
                        </Badge>
                      )}
                      {located.has(claim.claim_id) && (
                        <span className="text-xs" style={{ color: "var(--text-subtle)" }}>
                          Highlighted below
                        </span>
                      )}
                    </span>
                    <span className="block leading-relaxed" style={{ color: "var(--text)" }}>
                      {claim.statement}
                    </span>
                    {!claim.quote_verified && claim.verification_note && (
                      <span className="block text-xs" style={{ color: "var(--caution-text)" }}>
                        {claim.verification_note}
                      </span>
                    )}
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      )}

      <div className="space-y-1.5">
        <h3 className="text-sm font-semibold">Text retrieved from the page</h3>
        <p className="text-xs" style={{ color: "var(--text-subtle)" }}>
          Highlighted passages are the exact quotes used. Select one to focus its point above.
        </p>
        <div
          ref={textRef}
          className="rounded-xl border p-3.5 text-sm leading-relaxed whitespace-pre-wrap break-words"
          style={{ background: "var(--bg)", borderColor: "var(--border)" }}
        >
          {fullText ? (
            <HighlightedText
              text={fullText}
              claims={claims}
              activeClaimId={selectedClaimId}
              onSelectClaim={(cid) => onSelect(source.source_id, cid)}
            />
          ) : (
            <span style={{ color: "var(--text-muted)" }}>No text was saved for this source.</span>
          )}
        </div>
      </div>
    </div>
  );
}

export function SourceDrawer({ report, selectedSourceId, selectedClaimId, onSelect }: SourceDrawerProps) {
  if (!report) {
    return (
      <p className="rounded-xl border p-6 text-center text-sm" style={{ background: "var(--bg)", borderColor: "var(--border)", color: "var(--text-muted)" }}>
        Sources appear here as soon as they are read.
      </p>
    );
  }
  if (report.sources.length === 0) {
    return (
      <p className="rounded-xl border p-6 text-center text-sm" style={{ background: "var(--bg)", borderColor: "var(--border)", color: "var(--text-muted)" }}>
        No sources were saved for this report.
      </p>
    );
  }

  // Never fall back to another source: an unknown id must not show the wrong evidence.
  const source = selectedSourceId ? report.sources.find((s) => s.source_id === selectedSourceId) : null;
  if (selectedSourceId && !source) {
    return (
      <div className="space-y-3">
        <p className="rounded-xl border p-4 text-sm" style={{ background: "var(--caution-bg)", borderColor: "var(--caution-border)", color: "var(--caution-text)" }}>
          Source {sourceNumber(selectedSourceId)} isn't part of this report.
        </p>
        <SourceList report={report} onSelect={(sid) => onSelect(sid)} />
      </div>
    );
  }
  if (!source) return <SourceList report={report} onSelect={(sid) => onSelect(sid)} />;
  return <SourceReader report={report} source={source} selectedClaimId={selectedClaimId} onSelect={onSelect} />;
}
