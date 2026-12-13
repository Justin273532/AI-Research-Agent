import type { AtomicClaim, ConflictDossier, ReportSection, ResearchReport, SourceDocument } from "../types";
import { pluralize } from "./labels";

export type Tone = "ok" | "caution" | "danger" | "neutral" | "accent";

export interface EvidenceLevel {
  level: "strong" | "moderate" | "limited" | "contested";
  label: string;
  tone: Tone;
  /** Plain-language explanation of why this level was given. */
  reason: string;
}

const PRIMARY_TIERS = new Set(["primary_academic", "official_primary"]);

export const EVIDENCE_HELP: Array<{ label: string; tone: Tone; text: string }> = [
  { label: "Strong", tone: "ok", text: "Several independent sources agree and their quotes were confirmed." },
  { label: "Moderate", tone: "neutral", text: "Supported, but by fewer sources or with some unconfirmed quotes." },
  { label: "Limited", tone: "caution", text: "Thin support: one source, weaker sources, or unconfirmed quotes." },
  { label: "Contested", tone: "caution", text: "Credible sources disagree and the disagreement is still open." },
];

function claimsById(report: ResearchReport): Map<string, AtomicClaim> {
  return new Map(report.evidence_graph.claims.map((c) => [c.claim_id, c]));
}

export function conflictTouches(conflict: ConflictDossier, claimIds: Set<string>): boolean {
  return [...conflict.claim_a_ids, ...conflict.claim_b_ids].some((id) => claimIds.has(id));
}

function describe(
  sources: SourceDocument[],
  claims: AtomicClaim[],
  resolvedCount: number
): string {
  const domains = new Set(sources.map((s) => s.domain));
  const primary = sources.filter((s) => PRIMARY_TIERS.has(s.authority_tier)).length;
  const verified = claims.filter((c) => c.quote_verified).length;
  const parts = [
    `${pluralize(domains.size, "independent site")}`,
    primary > 0 ? `${primary} primary (papers or official)` : "no primary sources",
  ];
  if (claims.length > 0) parts.push(`${verified} of ${claims.length} quotes confirmed`);
  if (resolvedCount > 0) parts.push(`${pluralize(resolvedCount, "disagreement")} resolved`);
  return parts.join(" · ");
}

function levelFrom(
  score: number,
  sources: SourceDocument[],
  claims: AtomicClaim[],
  openConflicts: number,
  resolvedConflicts: number
): EvidenceLevel {
  const reason = describe(sources, claims, resolvedConflicts);
  const domains = new Set(sources.map((s) => s.domain)).size;
  if (openConflicts > 0) {
    return {
      level: "contested",
      label: "Contested",
      tone: "caution",
      reason: `${pluralize(openConflicts, "open disagreement")} · ${reason}`,
    };
  }
  if (score >= 0.8 && domains >= 2) return { level: "strong", label: "Strong evidence", tone: "ok", reason };
  if (score >= 0.6) return { level: "moderate", label: "Moderate evidence", tone: "neutral", reason };
  return { level: "limited", label: "Limited evidence", tone: "caution", reason };
}

export function sectionEvidence(report: ResearchReport, section: ReportSection): EvidenceLevel {
  const byId = claimsById(report);
  const claimIds = new Set(section.claim_ids);
  const claims = section.claim_ids.map((id) => byId.get(id)).filter((c): c is AtomicClaim => Boolean(c));
  const sourceSet = new Set(section.source_ids);
  const sources = report.sources.filter((s) => sourceSet.has(s.source_id));
  const touching = report.evidence_graph.conflicts.filter((k) => conflictTouches(k, claimIds));
  const open = touching.filter((k) => !k.resolved).length;
  return levelFrom(section.consensus_score, sources, claims, open, touching.length - open);
}

export function overallEvidence(report: ResearchReport): EvidenceLevel {
  const conflicts = report.evidence_graph.conflicts;
  const open = conflicts.filter((k) => !k.resolved).length;
  return levelFrom(report.overall_consensus, report.sources, report.evidence_graph.claims, open, conflicts.length - open);
}

/**
 * Evidence label for a saved-run row. Uses the same thresholds as the report header; the list
 * can't tell open from resolved disagreements, so those are shown separately as a count.
 */
export function evidenceFromSummary(consensus: number, sourcesCount: number): { label: string; tone: Tone } {
  if (consensus >= 0.8 && sourcesCount >= 2) return { label: "Strong evidence", tone: "ok" };
  if (consensus >= 0.6) return { label: "Moderate evidence", tone: "neutral" };
  return { label: "Limited evidence", tone: "caution" };
}

// ---------------------------------------------------------------------------
// Citation handling
// ---------------------------------------------------------------------------

const STOP = new Set(
  "a an and are as at be by for from has have in is it its of on or that the their this to was were with which while into than also more most can could will would".split(
    " "
  )
);

export function contentTokens(text: string): Set<string> {
  return new Set(
    text
      .toLowerCase()
      .replace(/[‘’“”"'`]/g, "")
      .split(/[^a-z0-9]+/)
      .filter((t) => t.length > 1 && !STOP.has(t))
  );
}

/** Rank one source's claims by how well they match the sentence a citation is attached to. */
export function rankClaimsForCitation(
  report: ResearchReport,
  sourceId: string,
  sentence: string,
  preferredClaimIds: string[] = []
): AtomicClaim[] {
  const preferred = new Set(preferredClaimIds);
  const sentenceTokens = contentTokens(sentence);
  const candidates = report.evidence_graph.claims.filter((c) => c.source_id === sourceId);
  const scored = candidates.map((claim) => {
    const claimTokens = contentTokens(`${claim.statement} ${claim.verbatim_quote}`);
    let overlap = 0;
    sentenceTokens.forEach((t) => {
      if (claimTokens.has(t)) overlap += /\d/.test(t) ? 2 : 1;
    });
    const score =
      overlap / Math.max(4, sentenceTokens.size) + (preferred.has(claim.claim_id) ? 0.2 : 0) + (claim.quote_verified ? 0.05 : 0);
    return { claim, score };
  });
  scored.sort((a, b) => b.score - a.score);
  return scored.map((s) => s.claim);
}

export interface CitationRef {
  key: string;
  sourceId: string;
  sentence: string;
  valid: boolean;
}

const CLAIM_REF_RE = /\s?\[\s*C\d+(?:\s*,\s*C\d+)*\s*\]/g;
const GROUP_RE = /\[\s*(S\d+(?:\s*[,;]\s*S\d+)+)\s*\]/g;
const SINGLE_RE = /\[(S\d+)\]/g;

function sentenceBefore(text: string, index: number): string {
  const before = text.slice(0, index).replace(/(\s*\[S\d+\])+\s*$/, "");
  let start = 0;
  for (let i = before.length - 2; i >= 0; i--) {
    const ch = before[i];
    if (ch === "\n" || ((ch === "." || ch === "!" || ch === "?") && /\s/.test(before[i + 1] || ""))) {
      start = i + 1;
      break;
    }
  }
  return before
    .slice(start)
    .replace(/\[S\d+\]/g, "")
    .replace(/[*_`#>]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * Turn `[S3]`-style citations into Markdown links (`[S3](#cite-c4)`) that the renderer
 * swaps for interactive chips, and remember the sentence each citation supports.
 */
export function prepareCitedMarkdown(
  text: string,
  validSourceIds: Set<string>,
  keyPrefix: string
): { markdown: string; refs: Map<string, CitationRef> } {
  const normalized = (text || "")
    .replace(CLAIM_REF_RE, "")
    .replace(GROUP_RE, (_m, inner: string) =>
      inner
        .split(/[,;]/)
        .map((s) => `[${s.trim()}]`)
        .join("")
    );

  const refs = new Map<string, CitationRef>();
  let counter = 0;
  const markdown = normalized.replace(SINGLE_RE, (_m, sid: string, offset: number) => {
    const key = `${keyPrefix}-${counter++}`;
    const valid = validSourceIds.has(sid);
    refs.set(key, { key, sourceId: sid, sentence: sentenceBefore(normalized, offset), valid });
    return `[${sid}](#cite-${key})`;
  });
  return { markdown, refs };
}

// ---------------------------------------------------------------------------
// Quote location inside source text
// ---------------------------------------------------------------------------

function normalizeWord(w: string): string {
  return w.toLowerCase().replace(/[‘’“”"'`]/g, "");
}

interface TokenSpan {
  word: string;
  start: number;
  end: number;
}

export function tokenizeWithSpans(text: string): TokenSpan[] {
  const spans: TokenSpan[] = [];
  const re = /[\p{L}\p{N}‘’“”"'`]+/gu;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    const word = normalizeWord(m[0]);
    if (word) spans.push({ word, start: m.index, end: m.index + m[0].length });
  }
  return spans;
}

/** Find where a (possibly lightly re-punctuated) quote occurs in the source text. */
export function findQuoteSpan(fullText: string, quote: string, spans?: TokenSpan[]): [number, number] | null {
  if (!quote || quote.trim().length < 12) return null;
  const direct = fullText.toLowerCase().indexOf(quote.trim().toLowerCase());
  if (direct !== -1) return [direct, direct + quote.trim().length];

  const qTokens = tokenizeWithSpans(quote).map((t) => t.word);
  if (qTokens.length < 4) return null;
  const tokens = spans || tokenizeWithSpans(fullText);
  outer: for (let i = 0; i <= tokens.length - qTokens.length; i++) {
    for (let j = 0; j < qTokens.length; j++) {
      if (tokens[i + j].word !== qTokens[j]) continue outer;
    }
    return [tokens[i].start, tokens[i + qTokens.length - 1].end];
  }
  return null;
}

export interface QuoteHighlight {
  claimId: string;
  start: number;
  end: number;
  verified: boolean;
}

/** Locate all claim quotes in a source text, dropping overlaps (earliest wins). */
export function locateQuotes(fullText: string, claims: AtomicClaim[]): QuoteHighlight[] {
  const spans = tokenizeWithSpans(fullText);
  const found: QuoteHighlight[] = [];
  for (const claim of claims) {
    const span = findQuoteSpan(fullText, claim.verbatim_quote, spans);
    if (span) found.push({ claimId: claim.claim_id, start: span[0], end: span[1], verified: claim.quote_verified });
  }
  found.sort((a, b) => a.start - b.start);
  const result: QuoteHighlight[] = [];
  let lastEnd = -1;
  for (const h of found) {
    if (h.start >= lastEnd) {
      result.push(h);
      lastEnd = h.end;
    }
  }
  return result;
}

/** Source IDs backing each side of a disagreement. */
export function conflictSideSources(report: ResearchReport, claimIds: string[]): string[] {
  const byId = claimsById(report);
  const ids = new Set<string>();
  claimIds.forEach((cid) => {
    const c = byId.get(cid);
    if (c) ids.add(c.source_id);
  });
  return [...ids].sort((a, b) => Number(a.slice(1)) - Number(b.slice(1)));
}
