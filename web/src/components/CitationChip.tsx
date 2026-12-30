import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { BookOpenText, CheckCircle2, ExternalLink, TriangleAlert, X } from "lucide-react";
import { rankClaimsForCitation, resolveReceiptProvenance, type CitationRef } from "../lib/evidence";
import {
  focusOpenedDialog,
  handlePopoverDialogKeyDown,
  isOutsidePopoverTarget,
  restoreDialogTriggerFocus,
} from "../lib/interaction-a11y";
import { TIER_LABELS, formatSourceDate, safeHttpUrl, sourceNumber } from "../lib/labels";
import type { ResearchReport } from "../types";
import { Badge, Button } from "./ui";

interface CitationChipProps {
  report: ResearchReport;
  citation: CitationRef;
  sectionClaimIds: string[];
  onOpenSource: (sourceId: string, claimId?: string) => void;
}

const POPOVER_WIDTH = 380;

/**
 * An inline citation. Clicking it opens a "receipt" popover showing the exact quote from the
 * cited source that best matches the sentence, whether that quote was confirmed on the page,
 * and a shortcut to read it in context. On small screens the popover becomes a bottom sheet.
 */
export function CitationChip({ report, citation, sectionClaimIds, onOpenSource }: CitationChipProps) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number; placement: "below" | "above" } | null>(null);
  const btnRef = useRef<HTMLButtonElement | null>(null);
  const popRef = useRef<HTMLDivElement | null>(null);
  const popId = useId();

  const source = report.sources.find((s) => s.source_id === citation.sourceId);
  const claims = open && source ? rankClaimsForCitation(report, citation.sourceId, citation.sentence, sectionClaimIds) : [];
  const best = claims[0];
  const bestReceipt = useMemo(
    () => (best && source ? resolveReceiptProvenance(best, source) : null),
    [best, source]
  );
  const anyVerified = report.evidence_graph.claims.some((c) => c.source_id === citation.sourceId && c.quote_verified);

  const close = useCallback((restoreFocus = false) => {
    setOpen(false);
    if (restoreFocus) restoreDialogTriggerFocus(btnRef.current);
  }, []);

  const place = useCallback(() => {
    const btn = btnRef.current;
    if (!btn) return;
    if (window.innerWidth < 640) {
      setPos(null); // bottom sheet
      return;
    }
    const rect = btn.getBoundingClientRect();
    const vh = window.innerHeight;
    // Only trust the measured height once the dialog is laid out at popover width.
    const measured = popRef.current && popRef.current.offsetWidth <= POPOVER_WIDTH + 2 ? popRef.current.offsetHeight : 0;
    const popHeight = Math.min(measured || 320, vh - 24);
    const left = Math.min(Math.max(12, rect.left + rect.width / 2 - POPOVER_WIDTH / 2), window.innerWidth - POPOVER_WIDTH - 12);
    const spaceBelow = vh - rect.bottom - 8;
    const spaceAbove = rect.top - 8;
    const placement = spaceBelow >= popHeight + 12 || spaceBelow >= spaceAbove ? "below" : "above";
    const rawTop = placement === "below" ? rect.bottom + 8 : rect.top - popHeight - 8;
    const top = Math.round(Math.min(Math.max(12, rawTop), vh - popHeight - 12));
    setPos((prev) =>
      prev && prev.top === top && prev.left === left && prev.placement === placement ? prev : { top, left, placement }
    );
  }, []);

  useLayoutEffect(() => {
    if (open) place();
  }, [open, place]);

  // Second pass: the first layout may have been at sheet width, so re-measure at popover width.
  useLayoutEffect(() => {
    if (open && pos) place();
  }, [open, pos, place]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent | TouchEvent) => {
      if (isOutsidePopoverTarget(e.target as Node | null, popRef.current, btnRef.current)) {
        close();
      }
    };
    const onKey = (e: KeyboardEvent) => {
      handlePopoverDialogKeyDown(e, popRef.current, document.activeElement, () => close(true));
    };
    const onMove = () => place();
    document.addEventListener("mousedown", onDown);
    document.addEventListener("touchstart", onDown);
    document.addEventListener("keydown", onKey, true);
    window.addEventListener("resize", onMove);
    window.addEventListener("scroll", onMove, true);
    // Move focus into the dialog for keyboard and screen-reader users
    const raf = requestAnimationFrame(() => focusOpenedDialog(popRef.current));
    return () => {
      cancelAnimationFrame(raf);
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("touchstart", onDown);
      document.removeEventListener("keydown", onKey, true);
      window.removeEventListener("resize", onMove);
      window.removeEventListener("scroll", onMove, true);
    };
  }, [open, close, place]);

  if (!citation.valid || !source) {
    return (
      <span
        className="cite-missing"
        role="note"
        aria-label="Unresolved citation: source was not retrieved"
        title="This citation pointed to a source that was never retrieved, so it was not counted."
      >
        ?
      </span>
    );
  }

  const href = safeHttpUrl(source.url);
  const num = sourceNumber(source.source_id);
  const isSheet = pos === null;

  return (
    <>
      <button
        ref={btnRef}
        type="button"
        className={`cite-chip ${anyVerified ? "" : "is-unverified"}`}
        aria-label={`Source ${num}: ${source.title}. Show supporting quote`}
        aria-expanded={open}
        aria-controls={open ? popId : undefined}
        aria-haspopup="dialog"
        onClick={() => setOpen((o) => !o)}
      >
        {num}
      </button>
      {open &&
        createPortal(
        <>
          {/* Portalled to <body> so sticky/animated ancestors can't clip or trap the fixed position. */}
          {isSheet && (
            <div className="fixed inset-0 z-40" style={{ background: "var(--overlay)" }} aria-hidden="true" />
          )}
          <div
            ref={popRef}
            id={popId}
            role="dialog"
            aria-label={`Supporting quote from source ${num}`}
            tabIndex={-1}
            className={`cite-popover fixed z-50 border text-left text-sm not-prose ${
              isSheet ? "inset-x-0 bottom-0 rounded-t-2xl max-h-[80dvh] overflow-y-auto" : "rounded-xl"
            }`}
            style={{
              background: "var(--surface)",
              borderColor: "var(--border-strong)",
              boxShadow: "var(--shadow-pop)",
              color: "var(--text)",
              lineHeight: 1.5,
              ...(isSheet ? {} : { top: pos.top, left: pos.left, width: POPOVER_WIDTH, maxHeight: "calc(100vh - 24px)", overflowY: "auto" }),
            }}
          >
            <div className="p-4 space-y-3">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <p className="text-xs font-semibold" style={{ color: "var(--text-muted)" }}>
                    Source {num} · {TIER_LABELS[source.authority_tier] || "Web article"}
                    {formatSourceDate(source.published_date, source.date_provenance)
                      ? ` · ${formatSourceDate(source.published_date, source.date_provenance)}`
                      : ""}
                  </p>
                  <p className="font-semibold leading-snug mt-0.5 line-clamp-2">{source.title}</p>
                  <p className="text-xs mt-0.5" style={{ color: "var(--text-subtle)" }}>
                    {source.domain}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => close(true)}
                  aria-label="Close"
                  className="shrink-0 w-8 h-8 inline-flex items-center justify-center rounded-md btn-press"
                  style={{ color: "var(--text-muted)" }}
                >
                  <X size={16} aria-hidden="true" />
                </button>
              </div>

              {best ? (
                <div className="space-y-2">
                  {best.quote_verified && bestReceipt?.provenance === "full_text" ? (
                    <Badge tone="ok" icon={<CheckCircle2 size={12} aria-hidden="true" />}>
                      Quote confirmed (full text)
                    </Badge>
                  ) : best.quote_verified && bestReceipt?.provenance === "saved_text" ? (
                    <Badge tone="neutral" icon={<CheckCircle2 size={12} aria-hidden="true" />}>
                      Quote confirmed (saved text · provenance unknown)
                    </Badge>
                  ) : best.quote_verified && bestReceipt?.provenance === "excerpt" ? (
                    <Badge tone="neutral" icon={<CheckCircle2 size={12} aria-hidden="true" />}>
                      {source.excerpt_kind === "intro_extract" || source.content_kind === "intro_extract"
                        ? "Quote confirmed (intro extract)"
                        : "Quote confirmed (excerpt only)"}
                    </Badge>
                  ) : (
                    <Badge tone="caution" icon={<TriangleAlert size={12} aria-hidden="true" />}>
                      Needs checking
                    </Badge>
                  )}
                  <blockquote
                    className="rounded-lg border-l-[3px] px-3 py-2"
                    style={{ background: "var(--surface-2)", borderColor: best.quote_verified ? "var(--ok-text)" : "var(--caution-border)" }}
                  >
                    “{best.verbatim_quote}”
                  </blockquote>
                  {!best.quote_verified && best.verification_note && (
                    <p className="text-xs" style={{ color: "var(--caution-text)" }}>
                      {best.verification_note}
                    </p>
                  )}
                  {claims.length > 1 && (
                    <p className="text-xs" style={{ color: "var(--text-subtle)" }}>
                      +{claims.length - 1} more {claims.length - 1 === 1 ? "point" : "points"} from this source
                    </p>
                  )}
                </div>
              ) : (
                <p className="text-sm" style={{ color: "var(--text-muted)" }}>
                  No specific quote was extracted from this source. Read the original to check this sentence.
                </p>
              )}

              <div className="flex flex-wrap gap-2 pt-1">
                <Button
                  size="sm"
                  variant="primary"
                  icon={<BookOpenText size={15} aria-hidden="true" />}
                  onClick={() => {
                    close(false);
                    onOpenSource(source.source_id, best?.claim_id);
                  }}
                >
                  Read in source
                </Button>
                {href && (
                  <a
                    href={href}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="no-print-url inline-flex items-center gap-1.5 min-h-[36px] px-3 rounded-lg border text-[13px] font-semibold btn-press"
                    style={{ background: "var(--surface)", borderColor: "var(--border-strong)", color: "var(--text)" }}
                  >
                    Open page <ExternalLink size={14} aria-hidden="true" />
                  </a>
                )}
              </div>
            </div>
          </div>
        </>,
        document.body
      )}
    </>
  );
}
