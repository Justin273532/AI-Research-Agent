import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, CheckCircle2, ChevronLeft, ChevronRight, ExternalLink, TriangleAlert } from "lucide-react";
import {
  locateQuotes,
  resolveReceiptProvenance,
  tokenizeWithSpans,
} from "../lib/evidence";
import {
  buildReceiptHighlightLabel,
  focusSourceReceiptTarget,
  handleReceiptHighlightKeyDown,
  nextReceiptSelection,
} from "../lib/interaction-a11y";
import {
  TIER_LABELS,
  TIER_ORDER,
  formatSourceDate,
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
  focusRequestKey?: number;
  onFocusHandled?: () => void;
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
                className="w-full text-left rounded-lg border p-3 flex gap-3 card-lift-surface btn-press"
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
                  <span className="block text-sm font-semibold leading-snug line-clamp-2 break-words">{s.title}</span>
                  <span className="block text-xs mt-1 break-words" style={{ color: "var(--text-muted)" }}>
                    {s.domain} · {TIER_LABELS[s.authority_tier] || "Web article"}
                    {formatSourceDate(s.published_date, s.date_provenance)
                      ? ` · ${formatSourceDate(s.published_date, s.date_provenance)}`
                      : ""}
                    {!s.full_text && s.content_kind === "intro_extract"
                      ? " · Intro extract"
                      : !s.full_text && s.content_kind === "search_snippet"
                      ? " · Search snippet"
                      : ""}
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
  const claimsById = useMemo(() => new Map(claims.map((c) => [c.claim_id, c])), [claims]);
  const parts: ReactNode[] = [];
  let cursor = 0;
  highlights.forEach((h, i) => {
    if (h.start > cursor) parts.push(<span key={`t${i}`}>{text.slice(cursor, h.start)}</span>);
    const quoteText = text.slice(h.start, h.end);
    const isActive = h.claimId === activeClaimId;
    const ariaLabel = buildReceiptHighlightLabel(quoteText, claimsById.get(h.claimId), h.verified);
    parts.push(
      <mark
        key={`m${i}`}
        data-claim-id={h.claimId}
        role="button"
        tabIndex={0}
        aria-pressed={isActive}
        aria-label={ariaLabel}
        className={`quote-mark ${h.verified ? "" : "is-unverified"} ${isActive ? "is-active" : ""}`}
        onClick={() => onSelectClaim(h.claimId)}
        onKeyDown={(e) => handleReceiptHighlightKeyDown(e, h.claimId, onSelectClaim)}
      >
        {quoteText}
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
  focusRequestKey = 0,
  onFocusHandled,
  onSelect,
}: {
  report: ResearchReport;
  source: SourceDocument;
  selectedClaimId: string | null;
  focusRequestKey?: number;
  onFocusHandled?: () => void;
  onSelect: (sourceId: string | null, claimId?: string | null) => void;
}) {
  const textRef = useRef<HTMLDivElement | null>(null);
  const claimsRef = useRef<HTMLUListElement | null>(null);
  const headingRef = useRef<HTMLHeadingElement | null>(null);
  const backBtnRef = useRef<HTMLButtonElement | null>(null);
  const topRef = useRef<HTMLDivElement | null>(null);
  const prevSourceIdRef = useRef<string>(source.source_id);
  const handledFocusKeyRef = useRef<number>(0);
  const claims = useMemo(
    () => report.evidence_graph.claims.filter((c) => c.source_id === source.source_id),
    [report, source.source_id]
  );
  const href = safeHttpUrl(source.url);
  const idx = report.sources.findIndex((s) => s.source_id === source.source_id);
  const prev = idx > 0 ? report.sources[idx - 1] : null;
  const next = idx < report.sources.length - 1 ? report.sources[idx + 1] : null;
  const fullText = source.full_text || "";
  const excerpt = source.excerpt || "";
  const isIntroExtract =
    source.excerpt_kind === "intro_extract" || source.content_kind === "intro_extract";

  const fullTextSpans = useMemo(() => (fullText ? tokenizeWithSpans(fullText) : []), [fullText]);
  const excerptSpans = useMemo(() => (excerpt ? tokenizeWithSpans(excerpt) : []), [excerpt]);

  const resolvedByClaimId = useMemo(() => {
    const map = new Map<string, ReturnType<typeof resolveReceiptProvenance>>();
    for (const claim of claims) {
      map.set(claim.claim_id, resolveReceiptProvenance(claim, source, fullTextSpans, excerptSpans));
    }
    return map;
  }, [claims, source, fullTextSpans, excerptSpans]);

  const hasExplicitFullTextClaims = useMemo(
    () => claims.some((c) => resolvedByClaimId.get(c.claim_id)?.provenance === "full_text"),
    [claims, resolvedByClaimId]
  );
  const hasSavedTextClaims = useMemo(
    () => claims.some((c) => resolvedByClaimId.get(c.claim_id)?.provenance === "saved_text"),
    [claims, resolvedByClaimId]
  );
  const hasVerifiedExcerptClaims = useMemo(
    () => claims.some((c) => resolvedByClaimId.get(c.claim_id)?.provenance === "excerpt"),
    [claims, resolvedByClaimId]
  );
  // If a legacy report has saved text in `full_text` without explicit `receipt_source`,
  // park its provenance as unknown ("saved_text") rather than asserting full-page retrieval.
  const primaryTextUnknownProvenance = Boolean(fullText) && !hasExplicitFullTextClaims && (
    hasSavedTextClaims || (claims.length > 0 && claims.every((c) => c.receipt_source == null))
  );
  const showFullTextSection = Boolean(fullText);
  const showExcerptSection = Boolean(excerpt) && (!showFullTextSection || hasVerifiedExcerptClaims);

  const fullTextClaims = useMemo(
    () =>
      claims.filter((claim) => {
        const res = resolvedByClaimId.get(claim.claim_id);
        if (claim.quote_verified) {
          return res?.provenance === "full_text" || res?.provenance === "saved_text";
        }
        return showFullTextSection;
      }),
    [claims, resolvedByClaimId, showFullTextSection]
  );

  const excerptClaims = useMemo(
    () =>
      claims.filter((claim) => {
        const res = resolvedByClaimId.get(claim.claim_id);
        if (claim.quote_verified) return res?.provenance === "excerpt";
        return !showFullTextSection && Boolean(excerpt);
      }),
    [claims, resolvedByClaimId, showFullTextSection, excerpt]
  );

  // Bring the selected quote into view; scroll to top only when switching to a different source
  useEffect(() => {
    const sourceChanged = prevSourceIdRef.current !== source.source_id;
    prevSourceIdRef.current = source.source_id;

    if (focusRequestKey > 0 && handledFocusKeyRef.current !== focusRequestKey) {
      handledFocusKeyRef.current = focusRequestKey;
      focusSourceReceiptTarget({
        textContainer: textRef.current,
        claimListContainer: claimsRef.current,
        heading: headingRef.current,
        fallbackControl: backBtnRef.current,
        claimId: selectedClaimId,
      });
      onFocusHandled?.();
      return;
    }

    const escapedId = selectedClaimId
      ? typeof CSS !== "undefined" && typeof CSS.escape === "function"
        ? CSS.escape(selectedClaimId)
        : selectedClaimId.replace(/"/g, '\\"')
      : null;
    const target = escapedId ? textRef.current?.querySelector(`mark[data-claim-id="${escapedId}"]`) : null;
    if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
    else if (sourceChanged) topRef.current?.scrollIntoView({ block: "nearest" });
  }, [source.source_id, selectedClaimId, focusRequestKey, onFocusHandled]);

  const fullHighlights = useMemo(
    () => (showFullTextSection ? locateQuotes(fullText, fullTextClaims) : []),
    [showFullTextSection, fullText, fullTextClaims]
  );
  const excerptHighlights = useMemo(
    () => (showExcerptSection ? locateQuotes(excerpt, excerptClaims) : []),
    [showExcerptSection, excerpt, excerptClaims]
  );
  const fullLocated = useMemo(() => new Set(fullHighlights.map((h) => h.claimId)), [fullHighlights]);
  const excerptLocated = useMemo(() => new Set(excerptHighlights.map((h) => h.claimId)), [excerptHighlights]);
  const hasUnverifiedFullHighlights = useMemo(() => fullHighlights.some((h) => !h.verified), [fullHighlights]);
  const hasUnverifiedExcerptHighlights = useMemo(() => excerptHighlights.some((h) => !h.verified), [excerptHighlights]);

  return (
    <div className="space-y-4 anim-panel" ref={topRef}>
      <div className="flex items-center justify-between gap-2">
        <Button ref={backBtnRef} size="sm" variant="ghost" icon={<ArrowLeft size={15} aria-hidden="true" />} onClick={() => onSelect(null)}>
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
            <ChevronLeft size={16} aria-hidden="true" />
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
            <ChevronRight size={16} aria-hidden="true" />
          </button>
        </div>
      </div>

      <div className="rounded-xl border p-4 space-y-2" style={{ background: "var(--bg)", borderColor: "var(--border)" }}>
        <p className="text-xs font-semibold" style={{ color: "var(--text-muted)" }}>
          Source {sourceNumber(source.source_id)}
        </p>
        <h2 ref={headingRef} tabIndex={-1} className="text-base font-semibold leading-snug break-words">
          {source.title}
        </h2>
        <div className="flex flex-wrap gap-1.5">
          <Badge tone="neutral">{TIER_LABELS[source.authority_tier] || "Web article"}</Badge>
          {formatSourceDate(source.published_date, source.date_provenance) && (
            <Badge tone="neutral">{formatSourceDate(source.published_date, source.date_provenance)}</Badge>
          )}
          {!fullText && isIntroExtract && <Badge tone="neutral">Intro extract</Badge>}
          {!fullText && !isIntroExtract && (source.excerpt_kind === "search_snippet" || source.content_kind === "search_snippet") && (
            <Badge tone="neutral">Search snippet</Badge>
          )}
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
          <ul ref={claimsRef} className="space-y-2">
            {claims.map((claim) => {
              const active = claim.claim_id === selectedClaimId;
              const resolved = resolvedByClaimId.get(claim.claim_id);
              const inFullText = fullLocated.has(claim.claim_id);
              const inExcerpt = excerptLocated.has(claim.claim_id);
              return (
                <li key={claim.claim_id}>
                  <button
                    type="button"
                    data-claim-id={claim.claim_id}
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
                      {claim.quote_verified && resolved?.provenance === "full_text" ? (
                        <Badge tone="ok" icon={<CheckCircle2 size={12} aria-hidden="true" />}>
                          Quote confirmed (full text)
                        </Badge>
                      ) : claim.quote_verified && resolved?.provenance === "saved_text" ? (
                        <Badge tone="neutral" icon={<CheckCircle2 size={12} aria-hidden="true" />}>
                          Quote confirmed (saved text · provenance unknown)
                        </Badge>
                      ) : claim.quote_verified && resolved?.provenance === "excerpt" ? (
                        <Badge tone="neutral" icon={<CheckCircle2 size={12} aria-hidden="true" />}>
                          {isIntroExtract ? "Quote confirmed (intro extract)" : "Quote confirmed (excerpt only)"}
                        </Badge>
                      ) : (
                        <Badge tone="caution" icon={<TriangleAlert size={12} aria-hidden="true" />}>
                          Needs checking
                        </Badge>
                      )}
                      {inFullText && (
                        <span className="text-xs" style={{ color: "var(--text-subtle)" }}>
                          {claim.quote_verified && resolved?.provenance === "full_text"
                            ? "Highlighted in full text below"
                            : claim.quote_verified && resolved?.provenance === "saved_text"
                            ? "Highlighted in saved text below"
                            : primaryTextUnknownProvenance
                            ? "Unverified passage shown in saved text below"
                            : "Unverified passage shown in full text below"}
                        </span>
                      )}
                      {!inFullText && inExcerpt && (
                        <span className="text-xs" style={{ color: "var(--text-subtle)" }}>
                          {claim.quote_verified && resolved?.provenance === "excerpt"
                            ? isIntroExtract
                              ? "Highlighted in intro extract below"
                              : "Highlighted in search excerpt below"
                            : isIntroExtract
                            ? "Unverified passage shown in intro extract below"
                            : "Unverified passage shown in excerpt below"}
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
                    {claim.quote_verified && resolved?.provenance === "none" && (
                      <span className="block text-xs" style={{ color: "var(--caution-text)" }}>
                        Quote text could not be located in the saved source copy.
                      </span>
                    )}
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      )}

      <div ref={textRef} className="space-y-4">
        {showExcerptSection && (
          <div className="space-y-1.5" data-receipt-section="excerpt">
            <h3 className="text-sm font-semibold">
              {isIntroExtract ? "Article intro extract (partial)" : "Search excerpt (partial snippet)"}
            </h3>
            <p className="text-xs" style={{ color: "var(--text-subtle)" }}>
              {hasUnverifiedExcerptHighlights
                ? isIntroExtract
                  ? "Solid highlights mark verified intro extract quotes; dashed amber highlights mark unverified passages needing a check."
                  : "Solid highlights mark verified excerpt quotes; dashed amber highlights mark unverified passages needing a check."
                : showFullTextSection
                ? isIntroExtract
                  ? "Highlighted passages below were verified only in the article intro extract, not in the full page text."
                  : "Highlighted passages below were verified only in the search excerpt, not in the full page text."
                : isIntroExtract
                ? "Only the article intro extract was saved for this source; the full page text was not retrieved."
                : "Only a search excerpt was saved for this source; the full page text was not retrieved."}
            </p>
            <div
              className="rounded-xl border p-3.5 text-sm leading-relaxed whitespace-pre-wrap break-words"
              style={{ background: "var(--bg)", borderColor: "var(--border)" }}
            >
              <HighlightedText
                text={excerpt}
                claims={excerptClaims}
                activeClaimId={selectedClaimId}
                onSelectClaim={(cid) => onSelect(source.source_id, nextReceiptSelection(selectedClaimId, cid))}
              />
            </div>
          </div>
        )}

        {showFullTextSection && (
          <div
            className="space-y-1.5"
            data-receipt-section={primaryTextUnknownProvenance ? "saved_text" : "full_text"}
          >
            <h3 className="text-sm font-semibold">
              {primaryTextUnknownProvenance ? "Saved source text (provenance unknown)" : "Full page text"}
            </h3>
            <p className="text-xs" style={{ color: "var(--text-subtle)" }}>
              {primaryTextUnknownProvenance
                ? hasUnverifiedFullHighlights
                  ? "This legacy report did not record whether saved text came from the full page or a search snippet. Solid highlights mark confirmed quotes; dashed amber highlights mark unverified passages."
                  : "This legacy report did not record whether saved text came from the full page or a search snippet. Highlighted passages match confirmed quotes in the saved copy."
                : hasUnverifiedFullHighlights
                ? "Solid highlights mark verified quotes; dashed amber highlights mark unverified passages needing a check. Select one to focus its point above."
                : "Highlighted passages match exact quotes verified in the retrieved page text. Select one to focus its point above."}
            </p>
            <div
              className="rounded-xl border p-3.5 text-sm leading-relaxed whitespace-pre-wrap break-words"
              style={{ background: "var(--bg)", borderColor: "var(--border)" }}
            >
              <HighlightedText
                text={fullText}
                claims={fullTextClaims}
                activeClaimId={selectedClaimId}
                onSelectClaim={(cid) => onSelect(source.source_id, nextReceiptSelection(selectedClaimId, cid))}
              />
            </div>
          </div>
        )}

        {!showFullTextSection && !showExcerptSection && (
          <div className="space-y-1.5">
            <h3 className="text-sm font-semibold">Saved source text</h3>
            <div
              className="rounded-xl border p-3.5 text-sm leading-relaxed whitespace-pre-wrap break-words"
              style={{ background: "var(--bg)", borderColor: "var(--border)" }}
            >
              <span style={{ color: "var(--text-muted)" }}>No text was saved for this source.</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export function SourceDrawer({
  report,
  selectedSourceId,
  selectedClaimId,
  focusRequestKey = 0,
  onFocusHandled,
  onSelect,
}: SourceDrawerProps) {
  const missingNoticeRef = useRef<HTMLParagraphElement | null>(null);
  const handledMissingFocusKeyRef = useRef<number>(0);
  const source = report && selectedSourceId ? report.sources.find((s) => s.source_id === selectedSourceId) : null;

  useEffect(() => {
    if (!report || !selectedSourceId || source) return;
    if (focusRequestKey > 0 && handledMissingFocusKeyRef.current !== focusRequestKey) {
      handledMissingFocusKeyRef.current = focusRequestKey;
      focusSourceReceiptTarget({ heading: missingNoticeRef.current, claimId: null });
      onFocusHandled?.();
    }
  }, [report, selectedSourceId, source, focusRequestKey, onFocusHandled]);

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
  if (selectedSourceId && !source) {
    return (
      <div className="space-y-3">
        <p
          ref={missingNoticeRef}
          tabIndex={-1}
          className="rounded-xl border p-4 text-sm"
          style={{ background: "var(--caution-bg)", borderColor: "var(--caution-border)", color: "var(--caution-text)" }}
        >
          Source {sourceNumber(selectedSourceId)} isn't part of this report.
        </p>
        <SourceList report={report} onSelect={(sid) => onSelect(sid)} />
      </div>
    );
  }
  if (!source) return <SourceList report={report} onSelect={(sid) => onSelect(sid)} />;
  return (
    <SourceReader
      report={report}
      source={source}
      selectedClaimId={selectedClaimId}
      focusRequestKey={focusRequestKey}
      onFocusHandled={onFocusHandled}
      onSelect={onSelect}
    />
  );
}
