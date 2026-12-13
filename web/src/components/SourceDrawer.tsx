import { useEffect, useRef } from "react";
import { TIER_LABELS, safeHttpUrl, sourceNumber } from "../lib/labels";
import type { ResearchReport } from "../types";

interface SourceDrawerProps {
  report: ResearchReport | null;
  selectedSourceId: string | null;
  highlightClaimId?: string | null;
  onSelectSource: (sourceId: string) => void;
}

function findNormalizedQuoteSpan(fullText: string, quote: string): [number, number] | null {
  if (!quote || quote.length < 12) return null;
  const directIdx = fullText.toLowerCase().indexOf(quote.toLowerCase());
  if (directIdx !== -1) {
    return [directIdx, directIdx + quote.length];
  }

  const normalizeTokens = (s: string) =>
    s
      .toLowerCase()
      .replace(/[\u2018\u2019\u201c\u201d"'`]/g, "")
      .replace(/[^\w\s]/g, " ")
      .split(/\s+/)
      .filter(Boolean);

  const qTokens = normalizeTokens(quote);
  if (qTokens.length < 4) return null;

  const tokenSpans: Array<{ word: string; start: number; end: number }> = [];
  const wordRe = /[\w\u2018\u2019\u201c\u201d"'`]+/g;
  let m: RegExpExecArray | null;
  while ((m = wordRe.exec(fullText)) !== null) {
    const cleaned = m[0].toLowerCase().replace(/[\u2018\u2019\u201c\u201d"'`]/g, "");
    if (cleaned) {
      tokenSpans.push({ word: cleaned, start: m.index, end: m.index + m[0].length });
    }
  }

  for (let i = 0; i <= tokenSpans.length - qTokens.length; i++) {
    let matched = true;
    for (let j = 0; j < qTokens.length; j++) {
      if (tokenSpans[i + j].word !== qTokens[j]) {
        matched = false;
        break;
      }
    }
    if (matched) {
      return [tokenSpans[i].start, tokenSpans[i + qTokens.length - 1].end];
    }
  }
  return null;
}

function renderHighlightedText(fullText: string, quotes: string[]) {
  let span: [number, number] | null = null;
  for (const q of quotes) {
    span = findNormalizedQuoteSpan(fullText, q);
    if (span) break;
  }
  if (!span) {
    return <span>{fullText}</span>;
  }
  const [start, end] = span;
  return (
    <>
      <span>{fullText.slice(0, start)}</span>
      <mark
        className="receipt-mark px-1 rounded border"
        style={{
          background: "var(--accent-soft)",
          color: "var(--accent-soft-text)",
          borderColor: "var(--accent-border)",
        }}
      >
        {fullText.slice(start, end)}
      </mark>
      <span>{fullText.slice(end)}</span>
    </>
  );
}

export function SourceDrawer({
  report,
  selectedSourceId,
  highlightClaimId,
  onSelectSource,
}: SourceDrawerProps) {
  const excerptRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const mark = excerptRef.current?.querySelector("mark");
    if (mark) {
      mark.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }, [selectedSourceId, highlightClaimId, report?.run_id]);

  if (!report) {
    return (
      <div className="rounded-xl border p-6 text-center text-sm" style={{ background: "var(--bg)", borderColor: "var(--border)", color: "var(--text-muted)" }}>
        Sources and confirmed quotes will appear here once a report loads.
      </div>
    );
  }

  const source = report.sources.find((s) => s.source_id === selectedSourceId) || report.sources[0];
  if (!source) {
    return (
      <div className="rounded-xl border p-6 text-center text-sm" style={{ background: "var(--bg)", borderColor: "var(--border)", color: "var(--text-muted)" }}>
        No sources were saved for this report.
      </div>
    );
  }

  const claims = report.evidence_graph.claims.filter((c) => c.source_id === source.source_id);
  const prioritizedQuotes = [
    ...claims.filter((c) => c.claim_id === highlightClaimId).map((c) => c.verbatim_quote),
    ...claims.map((c) => c.verbatim_quote),
  ];
  const validHref = safeHttpUrl(source.url);

  return (
    <div className="space-y-4">
      <div role="group" aria-label="Choose a source" className="flex flex-wrap gap-1.5">
        {report.sources.map((s) => {
          const active = s.source_id === source.source_id;
          return (
            <button
              key={s.source_id}
              type="button"
              aria-pressed={active}
              onClick={() => onSelectSource(s.source_id)}
              className="min-w-[40px] min-h-[40px] px-2.5 rounded-lg border text-sm font-semibold tabular-nums"
              style={
                active
                  ? { background: "var(--accent)", color: "var(--accent-fg)", borderColor: "var(--accent)" }
                  : { background: "var(--bg)", color: "var(--text)", borderColor: "var(--border)" }
              }
            >
              {sourceNumber(s.source_id)}
            </button>
          );
        })}
      </div>

      <div key={`${source.source_id}-${highlightClaimId || "none"}`} className="anim-panel space-y-4">
        <div className="rounded-xl border p-4 space-y-1.5 surface-morph" style={{ background: "var(--bg)", borderColor: "var(--border)" }}>
          {validHref ? (
            <a
              href={validHref}
              target="_blank"
              rel="noopener noreferrer"
              className="text-sm font-semibold underline underline-offset-4 break-words"
              style={{ color: "var(--accent)" }}
            >
              {source.title}
            </a>
          ) : (
            <div className="text-sm font-semibold">{source.title}</div>
          )}
          <div className="flex flex-wrap gap-1.5 text-xs" style={{ color: "var(--text-muted)" }}>
            <span>{source.domain}</span>
            <span>· {TIER_LABELS[source.authority_tier] || "Web article"}</span>
            {source.from_cache && <span>· Saved copy</span>}
          </div>
        </div>

        {claims.length > 0 && (
          <div className="space-y-2">
            <h3 className="text-sm font-semibold">Key points from this source</h3>
            {claims.map((claim) => {
              const isHighlighted = claim.claim_id === highlightClaimId;
              return (
                <div
                  key={claim.claim_id}
                  className="rounded-lg border p-3 text-sm space-y-1.5 surface-morph"
                  style={
                    isHighlighted
                      ? { background: "var(--accent-soft)", borderColor: "var(--accent)" }
                      : { background: "var(--bg)", borderColor: "var(--border)" }
                  }
                >
                  <div>
                    <span
                      className="inline-flex text-xs font-semibold px-2 py-0.5 rounded border"
                      style={
                        claim.quote_verified
                          ? { background: "var(--ok-bg)", color: "var(--ok-text)", borderColor: "var(--ok-border)" }
                          : { background: "var(--warn-bg)", color: "var(--warn-text)", borderColor: "var(--warn-border)" }
                      }
                    >
                      {claim.quote_verified ? "Quote confirmed" : "Needs check"}
                    </span>
                  </div>
                  <p className="leading-relaxed">{claim.statement}</p>
                  {claim.verbatim_quote && (
                    <blockquote
                      className="text-xs rounded-md border px-2.5 py-1.5"
                      style={{ background: "var(--surface)", borderColor: "var(--border)", color: "var(--text-muted)" }}
                    >
                      "{claim.verbatim_quote}"
                    </blockquote>
                  )}
                </div>
              );
            })}
          </div>
        )}

        <div className="space-y-1.5">
          <h3 className="text-sm font-semibold">Original text</h3>
          <div
            ref={excerptRef}
            className="rounded-xl border p-3.5 text-sm leading-relaxed whitespace-pre-wrap break-words max-h-72 overflow-y-auto"
            style={{ background: "var(--bg)", borderColor: "var(--border)" }}
          >
            {renderHighlightedText(source.full_text || source.excerpt || "No text saved.", prioritizedQuotes)}
          </div>
        </div>
      </div>
    </div>
  );
}
