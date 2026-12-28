import type { AtomicClaim, ConflictDossier, EvidenceEdge, ReportSection, ResearchReport, SourceDocument } from "../types";
import { pluralize } from "./labels.ts";

export type Tone = "ok" | "caution" | "danger" | "neutral" | "accent";

export interface EvidenceLevel {
  level: "strong" | "moderate" | "limited" | "contested";
  label: string;
  tone: Tone;
  /** Plain-language explanation of why this level was given. */
  reason: string;
}

const PRIMARY_TIERS = new Set(["primary_academic", "official_primary"]);

const MULTI_PART_PUBLIC_SUFFIXES = new Set([
  "co.uk", "org.uk", "ac.uk", "gov.uk", "nhs.uk", "police.uk", "mod.uk", "sch.uk", "me.uk", "net.uk",
  "com.au", "net.au", "org.au", "edu.au", "gov.au",
  "co.jp", "ne.jp", "or.jp", "go.jp", "ac.jp", "ed.jp", "gr.jp",
  "co.nz", "org.nz", "govt.nz", "ac.nz", "net.nz",
  "co.in", "org.in", "gov.in", "ac.in", "edu.in", "nic.in", "net.in",
  "com.br", "org.br", "gov.br", "edu.br", "net.br",
  "com.cn", "org.cn", "gov.cn", "edu.cn", "ac.cn", "net.cn",
  "com.sg", "org.sg", "gov.sg", "edu.sg",
  "co.kr", "or.kr", "go.kr", "ac.kr",
  "co.za", "org.za", "gov.za", "ac.za",
  "com.mx", "org.mx", "gob.mx", "edu.mx",
  "com.tw", "org.tw", "gov.tw", "edu.tw",
  "com.hk", "org.hk", "gov.hk", "edu.hk",
  "co.id", "or.id", "go.id", "ac.id", "sch.id", "web.id",
  "com.ph", "org.ph", "net.ph", "gov.ph", "edu.ph",
  "com.tr", "org.tr", "gov.tr", "edu.tr",
  "com.ar", "org.ar", "gov.ar", "edu.ar",
  "com.pl", "org.pl", "gov.pl", "edu.pl",
  "co.il", "org.il", "gov.il", "ac.il",
  "gc.ca", "europa.eu",
]);

const IPV4_RE = /^(?:\d{1,3}\.){3}\d{1,3}$/;

/**
 * Normalize a source domain or URL to a registrable-site grouping key for independence accounting.
 * Distinct subdomains, case variants, or explicit ports of the same site (e.g. `blog.example.com`
 * vs `docs.example.com`, or `docs.python.org:443` vs `docs.python.org`) map to one site key.
 */
export function extractSiteKey(domainOrUrl: string | null | undefined): string {
  const raw = (domainOrUrl || "").trim();
  if (!raw || raw.toLowerCase() === "unknown") return "";
  let host = "";
  try {
    const hasScheme = raw.includes("://");
    let target = raw;
    if (!hasScheme) {
      const colonCount = (raw.match(/:/g) || []).length;
      target = !raw.startsWith("[") && colonCount >= 2 ? `http://[${raw}]` : `http://${raw}`;
    }
    const parsed = new URL(target);
    if (hasScheme && parsed.protocol !== "http:" && parsed.protocol !== "https:") return "";
    host = parsed.hostname.toLowerCase();
  } catch {
    return "";
  }
  if (host.startsWith("[") && host.endsWith("]")) {
    host = host.slice(1, -1);
  }
  if (host.endsWith(".")) host = host.slice(0, -1);
  if (!host || host === "unknown" || host.startsWith(".") || host.endsWith(".") || host.includes("..")) {
    return "";
  }
  if (host.includes(":") || IPV4_RE.test(host)) return host;
  if (host.startsWith("www.") && host.split(".").length >= 3) {
    host = host.slice(4);
  }
  const labels = host.split(".");
  if (labels.length <= 2) return host;
  const lastTwo = labels.slice(-2).join(".");
  if (MULTI_PART_PUBLIC_SUFFIXES.has(lastTwo)) {
    return labels.slice(-3).join(".");
  }
  return lastTwo;
}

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
  const sites = new Set(sources.map((s) => extractSiteKey(s.domain || s.url)).filter(Boolean));
  const primary = sources.filter((s) => PRIMARY_TIERS.has(s.authority_tier)).length;
  const verified = claims.filter((c) => c.quote_verified).length;
  const parts = [
    `${pluralize(sites.size, "independent site")}`,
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
  resolvedConflicts: number,
  edges: EvidenceEdge[]
): EvidenceLevel {
  const reason = describe(sources, claims, resolvedConflicts);
  const sites = new Set(sources.map((s) => extractSiteKey(s.domain || s.url)).filter(Boolean)).size;
  if (openConflicts > 0) {
    return {
      level: "contested",
      label: "Contested",
      tone: "caution",
      reason: `${pluralize(openConflicts, "open disagreement")} · ${reason}`,
    };
  }
  const byId = new Map(claims.map((claim) => [claim.claim_id, claim]));
  const sourceSites = new Map(
    sources.map((source) => [source.source_id, extractSiteKey(source.domain || source.url)])
  );
  const hasVerifiedAgreement = edges.some((edge) => {
    if (edge.relation !== "supports") return false;
    const a = byId.get(edge.source_claim_id);
    const b = byId.get(edge.target_claim_id);
    const aSite = a && sourceSites.get(a.source_id);
    const bSite = b && sourceSites.get(b.source_id);
    return Boolean(a?.quote_verified && b?.quote_verified && aSite && bSite && aSite !== bSite);
  });
  if (score >= 0.8 && sites >= 2 && claims.every((claim) => claim.quote_verified) && hasVerifiedAgreement) {
    return { level: "strong", label: "Strong evidence", tone: "ok", reason };
  }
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
  return levelFrom(section.consensus_score, sources, claims, open, touching.length - open, report.evidence_graph.edges);
}

export function overallEvidence(report: ResearchReport): EvidenceLevel {
  const conflicts = report.evidence_graph.conflicts;
  const open = conflicts.filter((k) => !k.resolved).length;
  return levelFrom(report.overall_consensus, report.sources, report.evidence_graph.claims, open, conflicts.length - open, report.evidence_graph.edges);
}

/**
 * A saved-run summary lacks domain, verified-claim and relation data. Do not infer strong
 * evidence from a score and source count alone.
 */
export function evidenceFromSummary(consensus: number, sourcesCount: number): { label: string; tone: Tone } {
  if (sourcesCount === 0) return { label: "No sources", tone: "caution" };
  if (consensus >= 0.6) return { label: "Review evidence", tone: "neutral" };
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

const BQ_PREFIX_RE = /^(?:[ ]{0,3}>[ ]?)*/;
const FENCE_OPEN_RE = /^[ ]{0,3}(`{3,}|~{3,})([^\r\n]*)$/;
const INDENTED_CODE_RE = /^(?: {4}| {0,3}\t)/;
const HEADING_OR_HR_RE = /^(?:[ ]{0,3}#{1,6}(?:[ \t]|$)|[ ]{0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})$)/;
const LINK_REF_DEF_RE =
  /^[ ]{0,3}\[([^\[\]\r\n]+)\]:[ \t]*(?:<[^\r\n<>]*>|[^\s\r\n]+)(?:[ \t]+(?:"[^"\r\n]*"|'[^'\r\n]*'|\([^)\r\n]*\)))?[ \t]*$/;
const LINK_REF_LABEL_ONLY_RE = /^[ ]{0,3}\[([^\[\]\r\n]+)\]:[ \t]*$/;
const LINK_REF_DEST_LINE_RE =
  /^[ \t]*(?:<[^\r\n<>]*>|[^\s\r\n]+)(?:[ \t]+(?:"[^"\r\n]*"|'[^'\r\n]*'|\([^)\r\n]*\)))?[ \t]*$/;
// Mirrors backend `_CITATION_GROUP_RE`: matches single, multi, mixed (S#/C#), and claim-only
// citation groups using horizontal whitespace only (never crosses newlines or inline Markdown links).
const CITATION_GROUP_RE = /[ \t]?\[[ \t]*([SC]\d+(?:[ \t]*[,;][ \t]*[SC]\d+)*)[ \t]*\](?![ \t]*\()/g;
const SOURCE_ID_TOKEN_RE = /\bS\d+\b/g;

function isBackslashEscaped(text: string, pos: number): boolean {
  let backslashes = 0;
  let i = pos - 1;
  while (i >= 0 && text[i] === "\\") {
    backslashes += 1;
    i -= 1;
  }
  return backslashes % 2 === 1;
}

function stripBlockquotePrefix(line: string): { depth: number; rest: string } {
  const match = line.match(BQ_PREFIX_RE);
  const prefix = match ? match[0] : "";
  let depth = 0;
  for (let i = 0; i < prefix.length; i++) {
    if (prefix[i] === ">") depth += 1;
  }
  return { depth, rest: line.slice(prefix.length) };
}

function splitInlineCodeSpans(text: string): Array<{ kind: "prose" | "code"; text: string }> {
  const segments: Array<{ kind: "prose" | "code"; text: string }> = [];
  const n = text.length;
  let pos = 0;
  let proseStart = 0;

  while (pos < n) {
    if (text[pos] !== "`") {
      pos += 1;
      continue;
    }
    // Escaped backticks in prose do NOT open a CommonMark code span.
    if (isBackslashEscaped(text, pos)) {
      pos += 1;
      continue;
    }
    let tickEnd = pos;
    while (tickEnd < n && text[tickEnd] === "`") tickEnd += 1;
    const tickLen = tickEnd - pos;
    const ticks = text.slice(pos, tickEnd);

    // CommonMark: inside an open code span, backslashes are literal and do NOT escape closing ticks.
    let searchFrom = tickEnd;
    let closeIdx = -1;
    while (searchFrom < n) {
      const idx = text.indexOf(ticks, searchFrom);
      if (idx === -1) break;
      const after = idx + tickLen;
      if ((idx === 0 || text[idx - 1] !== "`") && (after === n || text[after] !== "`")) {
        closeIdx = idx;
        break;
      }
      let runEnd = idx;
      while (runEnd < n && text[runEnd] === "`") runEnd += 1;
      searchFrom = runEnd;
    }

    if (closeIdx !== -1) {
      if (pos > proseStart) segments.push({ kind: "prose", text: text.slice(proseStart, pos) });
      const codeEnd = closeIdx + tickLen;
      segments.push({ kind: "code", text: text.slice(pos, codeEnd) });
      pos = codeEnd;
      proseStart = pos;
    } else {
      pos = tickEnd;
    }
  }

  if (proseStart < n) segments.push({ kind: "prose", text: text.slice(proseStart) });
  return segments;
}

export function splitMarkdownCodeSegments(text: string): Array<{ kind: "prose" | "code"; text: string }> {
  if (!text) return [];
  const lines = text.match(/[^\n]*\n|[^\n]+/g) || [];
  const rawSegments: Array<{ kind: "prose" | "code"; text: string }> = [];
  let proseBuf: string[] = [];
  let codeBuf: string[] = [];
  let fenceChar = "";
  let fenceLen = 0;
  let fenceBqDepth = 0;
  let inIndentedCode = false;
  let indentedBqDepth = 0;
  let prevAllowsIndentedCode = true;
  let prevBqDepth = 0;

  const flushProse = () => {
    if (proseBuf.length > 0) {
      rawSegments.push({ kind: "prose", text: proseBuf.join("") });
      proseBuf = [];
    }
  };
  const flushCode = () => {
    if (codeBuf.length > 0) {
      rawSegments.push({ kind: "code", text: codeBuf.join("") });
      codeBuf = [];
    }
  };

  for (const line of lines) {
    const { depth: bqDepth, rest } = stripBlockquotePrefix(line);
    const restNoNl = rest.replace(/\r?\n$/, "");
    const isBlank = restNoNl.trim() === "";

    if (fenceLen > 0) {
      if (bqDepth < fenceBqDepth) {
        flushCode();
        fenceChar = "";
        fenceLen = 0;
        fenceBqDepth = 0;
        prevAllowsIndentedCode = true;
      } else {
        codeBuf.push(line);
        if (bqDepth === fenceBqDepth) {
          const closing = restNoNl.trim();
          const leadingSpaces = restNoNl.length - restNoNl.replace(/^ +/, "").length;
          if (
            leadingSpaces <= 3 &&
            closing.length >= fenceLen &&
            [...closing].every((ch) => ch === fenceChar)
          ) {
            flushCode();
            fenceChar = "";
            fenceLen = 0;
            fenceBqDepth = 0;
            prevAllowsIndentedCode = true;
          }
        }
        prevBqDepth = bqDepth;
        continue;
      }
    }

    if (inIndentedCode) {
      if (isBlank && bqDepth >= indentedBqDepth) {
        codeBuf.push(line);
        prevBqDepth = bqDepth;
        continue;
      }
      if (!isBlank && bqDepth === indentedBqDepth && INDENTED_CODE_RE.test(restNoNl)) {
        codeBuf.push(line);
        prevBqDepth = bqDepth;
        continue;
      }
      flushCode();
      inIndentedCode = false;
      prevAllowsIndentedCode = true;
    }

    // Entering a deeper blockquote starts a new container where indented code is valid immediately.
    if (bqDepth > prevBqDepth) {
      prevAllowsIndentedCode = true;
    }

    const fenceMatch = restNoNl.match(FENCE_OPEN_RE);
    if (fenceMatch) {
      const marker = fenceMatch[1];
      const info = fenceMatch[2];
      if (!(marker[0] === "`" && info.includes("`"))) {
        flushProse();
        fenceChar = marker[0];
        fenceLen = marker.length;
        fenceBqDepth = bqDepth;
        codeBuf.push(line);
        prevBqDepth = bqDepth;
        continue;
      }
    }

    if (prevAllowsIndentedCode && !isBlank && INDENTED_CODE_RE.test(restNoNl)) {
      flushProse();
      inIndentedCode = true;
      indentedBqDepth = bqDepth;
      codeBuf.push(line);
      prevBqDepth = bqDepth;
      continue;
    }

    proseBuf.push(line);
    prevAllowsIndentedCode = isBlank || HEADING_OR_HR_RE.test(restNoNl);
    prevBqDepth = bqDepth;
  }

  if (fenceLen > 0 || inIndentedCode) flushCode();
  else flushProse();

  const segments: Array<{ kind: "prose" | "code"; text: string }> = [];
  for (const seg of rawSegments) {
    if (seg.kind === "code") segments.push(seg);
    else segments.push(...splitInlineCodeSpans(seg.text));
  }
  return segments;
}

function matchLinkRefDefLabel(line: string, nextLine?: string): string | null {
  const { depth: bqDepth, rest } = stripBlockquotePrefix(line);
  const m = rest.match(LINK_REF_DEF_RE);
  if (m) return m[1].trim().replace(/\s+/g, " ").toLowerCase();
  const mLabel = rest.match(LINK_REF_LABEL_ONLY_RE);
  if (mLabel && nextLine !== undefined) {
    const { depth: nextDepth, rest: nextRest } = stripBlockquotePrefix(nextLine);
    if (nextDepth === bqDepth && LINK_REF_DEST_LINE_RE.test(nextRest)) {
      return mLabel[1].trim().replace(/\s+/g, " ").toLowerCase();
    }
  }
  return null;
}

function collectDefinedLinkLabels(segments: Array<{ kind: "prose" | "code"; text: string }>): Set<string> {
  const labels = new Set<string>();
  for (const seg of segments) {
    if (seg.kind !== "prose") continue;
    const lines = seg.text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const label = matchLinkRefDefLabel(lines[i], lines[i + 1]);
      if (label !== null) labels.add(label);
    }
  }
  return labels;
}

function isLinkRefDefinitionAt(chunk: string, bracketPos: number, chunkAtLineStart: boolean): boolean {
  const nlBefore = chunk.lastIndexOf("\n", bracketPos - 1);
  let lineStart: number;
  if (nlBefore === -1) {
    if (!chunkAtLineStart) return false;
    lineStart = 0;
  } else {
    lineStart = nlBefore + 1;
  }
  const nlAfter = chunk.indexOf("\n", bracketPos);
  const line = nlAfter === -1 ? chunk.slice(lineStart) : chunk.slice(lineStart, nlAfter);
  let nextLine: string | undefined;
  if (nlAfter !== -1) {
    const nextEnd = chunk.indexOf("\n", nlAfter + 1);
    nextLine = nextEnd === -1 ? chunk.slice(nlAfter + 1) : chunk.slice(nlAfter + 1, nextEnd);
  }
  if (matchLinkRefDefLabel(line, nextLine) === null) return false;
  const { rest } = stripBlockquotePrefix(line);
  const prefixLen = line.length - rest.length;
  const defBracketPos = lineStart + prefixLen + rest.indexOf("[");
  return defBracketPos === bracketPos;
}

function shouldSkipCitationMatch(
  chunk: string,
  match: RegExpExecArray,
  chunkAtLineStart: boolean,
  definedLinkLabels: Set<string>
): boolean {
  const start = match.index;
  const end = start + match[0].length;
  const hasLead = match[0].startsWith(" ") || match[0].startsWith("\t");
  const bracketPos = start + (hasLead ? 1 : 0);

  if (isBackslashEscaped(chunk, bracketPos)) return true;
  if (isLinkRefDefinitionAt(chunk, bracketPos, chunkAtLineStart)) return true;

  const normLabel = match[1].trim().replace(/\s+/g, " ").toLowerCase();
  // Shortcut `[S1]`, collapsed `[S1][]`, or full `[guide][S1]` reference link when `[S1]: url` is defined.
  if (definedLinkLabels.has(normLabel)) return true;

  // Full reference link `[S1][defined-ref]` where `[defined-ref]: url` is defined.
  if (chunk[end] === "[") {
    const closeRef = chunk.indexOf("]", end + 1);
    if (closeRef !== -1 && !chunk.slice(end + 1, closeRef).includes("\n")) {
      const nextLabel = chunk.slice(end + 1, closeRef).trim().replace(/\s+/g, " ").toLowerCase();
      if (definedLinkLabels.has(nextLabel)) return true;
    }
  }
  return false;
}

/** Extract inline prose source IDs (`S#`) matching backend `extract_inline_citations`. */
export function extractInlineCitations(text: string): string[] {
  if (!text) return [];
  const segments = splitMarkdownCodeSegments(text);
  const definedLinkLabels = collectDefinedLinkLabels(segments);
  const found: string[] = [];
  let prevChunkEndedNl = true;

  for (const seg of segments) {
    if (seg.kind !== "prose") {
      prevChunkEndedNl = seg.text.endsWith("\n");
      continue;
    }
    CITATION_GROUP_RE.lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = CITATION_GROUP_RE.exec(seg.text)) !== null) {
      if (shouldSkipCitationMatch(seg.text, match, prevChunkEndedNl, definedLinkLabels)) {
        continue;
      }
      const uniqueIds = [...new Set(match[1].match(SOURCE_ID_TOKEN_RE) || [])];
      found.push(...uniqueIds);
    }
    prevChunkEndedNl = seg.text.endsWith("\n");
  }
  return found;
}

const MAX_SENTENCE_CONTEXT_CHARS = 500;

const NON_TERMINAL_ABBREVIATIONS = new Set([
  "dr", "mr", "mrs", "ms", "prof", "st", "rev", "gen", "gov", "sen", "rep", "pres",
  "capt", "lt", "col", "sgt", "fig", "figs", "ref", "refs", "eq", "eqs", "sec", "ch",
  "vol", "no", "nos", "pp", "vs", "cf", "ed", "eds", "approx", "est", "dept",
  "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
]);

const CONTINUATION_ABBREVIATIONS = new Set(["etc", "jr", "sr", "inc", "ltd", "corp", "co"]);
const DOTTED_INITIALISM_RE = /(?:^|[\s([{"'“‘])(?:[a-z]{1,2}\.){2,}$/i;
const ALWAYS_MID_DOTTED_RE = /(?:^|[\s([{"'“‘])(?:e\.g|i\.e)\.$/i;
const ET_AL_RE = /(?:^|[\s([{"'“‘])et\s+al\.$/i;
const TITLE_INITIAL_RE = /(?:^|[\s([{"'“‘])(?:[Dd]r|[Mm]rs?|[Mm]s|[Pp]rof)\.\s+[A-Z]\.$/;

function isAbbreviationPeriod(prefixWithDot: string, afterDot: string): boolean {
  const nextNonSpace = afterDot[0] || "";
  if (ALWAYS_MID_DOTTED_RE.test(prefixWithDot) || ET_AL_RE.test(prefixWithDot) || TITLE_INITIAL_RE.test(prefixWithDot)) {
    return true;
  }
  // Chained initials like "J. R. Smith"
  if (/(?:^|[\s([{"'“‘])[A-Z]\.$/.test(prefixWithDot) && /^[A-Z]\./.test(afterDot)) {
    return true;
  }
  const wordMatch = prefixWithDot.match(/(?:^|[\s([{"'“‘])([a-z]{1,8})\.$/i);
  if (wordMatch) {
    const word = wordMatch[1].toLowerCase();
    if (NON_TERMINAL_ABBREVIATIONS.has(word)) return true;
    if (word === "p" && /^\d/.test(afterDot)) return true;
    if (CONTINUATION_ABBREVIATIONS.has(word)) {
      return Boolean(nextNonSpace) && /^[a-z0-9,;)\]]/.test(nextNonSpace);
    }
  }
  if (DOTTED_INITIALISM_RE.test(prefixWithDot)) {
    return Boolean(nextNonSpace) && /^[a-z0-9,;)\]]/.test(nextNonSpace);
  }
  return false;
}

export function sentenceBefore(text: string, index: number): string {
  const fullBefore = text.slice(0, index).replace(/(\s*\[S\d+\])+\s*$/, "");
  const windowStart = Math.max(0, fullBefore.length - MAX_SENTENCE_CONTEXT_CHARS);
  const before = fullBefore.slice(windowStart);
  let start = 0;
  let foundBoundary = false;

  for (let i = before.length - 2; i >= 0; i--) {
    const ch = before[i];
    if (ch === "\n") {
      start = i + 1;
      foundBoundary = true;
      break;
    }
    if ((ch === "." || ch === "!" || ch === "?") && /\s/.test(before[i + 1] || "")) {
      if (ch === ".") {
        const afterDot = before.slice(i + 1).trimStart();
        if (isAbbreviationPeriod(before.slice(0, i + 1), afterDot)) {
          continue;
        }
      }
      start = i + 1;
      foundBoundary = true;
      break;
    }
  }

  // If clipped by the bounded lookback window with no sentence boundary, advance past any partial word.
  if (!foundBoundary && windowStart > 0 && !/\s/.test(fullBefore[windowStart - 1] || "")) {
    const firstSpace = before.search(/\s/);
    if (firstSpace !== -1 && firstSpace + 1 < before.length) {
      start = firstSpace + 1;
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
 * Turn `[S3]`-style (and mixed `[S3, C5]`) citations into Markdown links (`[S3](#cite-c4)`)
 * that the renderer swaps for interactive chips, stripping claim-only groups while leaving
 * ordinary brackets, code spans/fences, Markdown links, and paragraph newlines intact.
 */
export function prepareCitedMarkdown(
  text: string,
  validSourceIds: Set<string>,
  keyPrefix: string
): { markdown: string; refs: Map<string, CitationRef> } {
  const refs = new Map<string, CitationRef>();
  if (!text) return { markdown: "", refs };

  const segments = splitMarkdownCodeSegments(text);
  const definedLinkLabels = collectDefinedLinkLabels(segments);
  let counter = 0;
  const outParts: string[] = [];
  let plainPrefix = "";

  for (const seg of segments) {
    if (seg.kind === "code") {
      outParts.push(seg.text);
      plainPrefix += seg.text;
      continue;
    }

    const chunk = seg.text;
    const chunkAtLineStart = outParts.length === 0 || outParts[outParts.length - 1].endsWith("\n");
    const pieces: string[] = [];
    let cursor = 0;
    let droppedAny = false;
    let pendingSpaceEnd = -1;

    CITATION_GROUP_RE.lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = CITATION_GROUP_RE.exec(chunk)) !== null) {
      if (shouldSkipCitationMatch(chunk, match, chunkAtLineStart, definedLinkLabels)) {
        continue;
      }

      const start = match.index;
      const end = start + match[0].length;
      const beforeText = chunk.slice(cursor, start);
      pieces.push(beforeText);
      plainPrefix += beforeText;

      const hasLead = match[0].startsWith(" ") || match[0].startsWith("\t");
      const sourceIds = [...new Set(match[1].match(SOURCE_ID_TOKEN_RE) || [])];
      if (sourceIds.length === 0) {
        droppedAny = true;
        pendingSpaceEnd = hasLead || start === pendingSpaceEnd ? end : -1;
        const atLineStart = (start === 0 && chunkAtLineStart) || (start > 0 && chunk[start - 1] === "\n");
        if (
          !hasLead &&
          atLineStart &&
          end < chunk.length &&
          (chunk[end] === " " || chunk[end] === "\t")
        ) {
          cursor = end + 1;
        } else {
          cursor = end;
        }
        continue;
      }

      const sentence = sentenceBefore(plainPrefix, plainPrefix.length);
      const carrySpace = !hasLead && start === pendingSpaceEnd;
      const lead = hasLead || carrySpace ? " " : "";
      pendingSpaceEnd = -1;
      const links = sourceIds
        .map((sid) => {
          const key = `${keyPrefix}-${counter++}`;
          refs.set(key, { key, sourceId: sid, sentence, valid: validSourceIds.has(sid) });
          return `[${sid}](#cite-${key})`;
        })
        .join("");
      pieces.push(lead + links);
      cursor = end;
    }

    const tail = chunk.slice(cursor);
    pieces.push(tail);
    plainPrefix += tail;

    let renderedChunk = pieces.join("");
    if (droppedAny) {
      renderedChunk = renderedChunk.replace(/[ \t]+([.,;:!?])/g, "$1");
    }
    outParts.push(renderedChunk);
  }

  return { markdown: outParts.join(""), refs };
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

// Mirror the backend receipt number grammar (signs, decimals, grouping, percent/permille,
// currency, ranges, ratios/fractions, and scientific notation) while keeping source offsets.
const RECEIPT_HS = "[ \\t\\u00a0\\u202f]";
const RECEIPT_SIGN = "[+\\-\\u2212\\u00b1]";
const RECEIPT_CURR_SYM = "[$€£¥₹₩¢₽₺₴₦₱₫฿₪₡₲₵₸\\uff04\\uffe0\\uffe1\\uffe5\\uffe6]";
const RECEIPT_WORD_CHAR = "[\\p{L}\\p{N}_]";
const RECEIPT_NOT_WORD = "(?<![\\p{L}\\p{N}_])";
const RECEIPT_CURR_PREFIX = `(?:${RECEIPT_NOT_WORD}[a-z]{1,3}\\$|${RECEIPT_CURR_SYM})`;
const RECEIPT_COMPOUND_CURR = `(?:[a-z]{1,3}\\$|${RECEIPT_CURR_SYM})`;
const RECEIPT_CORE_NUM = `(?:\\p{Nd}+(?:[.,'\\u2019]\\p{Nd}+|${RECEIPT_HS}\\p{Nd}{3}(?!\\p{Nd}))*|[.,]\\p{Nd}+)(?:[eE][+\\-\\u2212]?\\p{Nd}+)?`;
const RECEIPT_NUM_SUFFIX = `(?:${RECEIPT_HS}*[%\\u2030\\u2031\\uff05\\ufe6a\\u066a]\\+?|\\+(?!${RECEIPT_HS}*(?:${RECEIPT_COMPOUND_CURR}|\\p{Nd}|[.,]\\p{Nd}))|${RECEIPT_HS}*${RECEIPT_CURR_SYM}(?!${RECEIPT_HS}*${RECEIPT_SIGN}?${RECEIPT_HS}*(?:\\p{Nd}|[.,]\\p{Nd}))|${RECEIPT_WORD_CHAR}*)`;
const RECEIPT_ATOM_PREFIX = `(?:${RECEIPT_NOT_WORD}${RECEIPT_SIGN}${RECEIPT_HS}*(?:${RECEIPT_CURR_PREFIX}${RECEIPT_HS}*)?|${RECEIPT_CURR_PREFIX}${RECEIPT_HS}*(?:${RECEIPT_SIGN}${RECEIPT_HS}*)?|${RECEIPT_NOT_WORD})`;
const RECEIPT_COMPOUND_ATOM = `(?:${RECEIPT_SIGN}${RECEIPT_HS}*(?:${RECEIPT_COMPOUND_CURR}${RECEIPT_HS}*)?|${RECEIPT_COMPOUND_CURR}${RECEIPT_HS}*(?:${RECEIPT_SIGN}${RECEIPT_HS}*)?)?${RECEIPT_CORE_NUM}${RECEIPT_NUM_SUFFIX}`;
const RECEIPT_COMPOUND_SEP = `(?:${RECEIPT_HS}*[-\\u2010\\u2011\\u2012\\u2013\\u2014\\u2212~\\u00b1/\\u2044\\u2215\\uff0f\\u2236]${RECEIPT_HS}*|${RECEIPT_HS}+:${RECEIPT_HS}+|:)`;
const RECEIPT_NUMBER_RE = new RegExp(
  `${RECEIPT_ATOM_PREFIX}${RECEIPT_CORE_NUM}${RECEIPT_NUM_SUFFIX}(?:${RECEIPT_COMPOUND_SEP}${RECEIPT_COMPOUND_ATOM})*`,
  "gu"
);

export function tokenizeWithSpans(text: string): TokenSpan[] {
  const spans: TokenSpan[] = [];
  const lowered = text.toLowerCase();
  // Lowercasing can expand a code point (e.g. U+0130). Map normalized UTF-16
  // offsets back to original text so receipt highlights still land correctly.
  const starts: number[] = [];
  const ends: number[] = [];
  let originalOffset = 0;
  for (const char of text) {
    for (let i = 0; i < char.toLowerCase().length; i++) {
      starts.push(originalOffset);
      ends.push(originalOffset + char.length);
    }
    originalOffset += char.length;
  }
  const span = (word: string, start: number, end: number) => ({
    word, start: starts[start], end: ends[end - 1],
  });
  const prose = (chunk: string, offset: number) => {
    const re = /[\p{L}\p{N}_‘’“”"'\x60]+/gu;
    for (const match of chunk.matchAll(re)) {
      const word = normalizeWord(match[0]);
      if (word) spans.push(span(word, offset + match.index!, offset + match.index! + match[0].length));
    }
  };
  let end = 0;
  for (const match of lowered.matchAll(RECEIPT_NUMBER_RE)) {
    const start = match.index!;
    prose(lowered.slice(end, start), end);
    end = start + match[0].length;
    spans.push(span(match[0].replace(/\s+/g, " "), start, end));
  }
  prose(lowered.slice(end), end);
  return spans;
}

/** Locate only whole receipt tokens; never highlight a raw substring or guess a paraphrase. */
export function findQuoteSpan(fullText: string, quote: string, spans?: TokenSpan[]): [number, number] | null {
  const qTokens = tokenizeWithSpans(quote).map((t) => t.word);
  if ([...qTokens.join(" ")].length < 12) return null;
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

export type ReceiptSource = "full_text" | "excerpt" | "saved_text" | "none";

export interface ResolvedReceipt {
  provenance: ReceiptSource;
  span: [number, number] | null;
}

/**
 * Resolve which saved source text (`full_text` vs `excerpt`) actually verifies a claim receipt
 * and locate its exact token span inside that text. Never upgrades an unverified claim.
 *
 * Legacy saved reports lack `receipt_source` and historically copied failed-fetch snippets into
 * `full_text` (while truncating `excerpt` to 450 chars). For legacy claims located in `full_text`,
 * return `"saved_text"` so highlights are preserved without misclaiming full-page provenance.
 */
export function resolveReceiptProvenance(
  claim: AtomicClaim,
  source: SourceDocument,
  fullTextSpans?: TokenSpan[],
  excerptSpans?: TokenSpan[]
): ResolvedReceipt {
  if (!claim.quote_verified || claim.receipt_source === "none") {
    return { provenance: "none", span: null };
  }
  const fullText = source.full_text || "";
  const excerpt = source.excerpt || "";

  if (claim.receipt_source === "full_text") {
    const span = fullText ? findQuoteSpan(fullText, claim.verbatim_quote, fullTextSpans) : null;
    return span ? { provenance: "full_text", span } : { provenance: "none", span: null };
  }
  if (claim.receipt_source === "excerpt") {
    const span = excerpt ? findQuoteSpan(excerpt, claim.verbatim_quote, excerptSpans) : null;
    return span ? { provenance: "excerpt", span } : { provenance: "none", span: null };
  }

  // Legacy saved report without explicit `receipt_source`:
  // - If only `excerpt` exists (or quote appears only in `excerpt`), provenance is unambiguously `excerpt`.
  // - If quote appears in `full_text`, provenance is unknown (`saved_text`) because legacy fallbacks
  //   also stored search snippets (>450 chars or <=450 chars) in `full_text`.
  if (fullText) {
    const fullSpan = findQuoteSpan(fullText, claim.verbatim_quote, fullTextSpans);
    if (fullSpan) return { provenance: "saved_text", span: fullSpan };
  }
  if (excerpt) {
    const excerptSpan = findQuoteSpan(excerpt, claim.verbatim_quote, excerptSpans);
    if (excerptSpan) return { provenance: "excerpt", span: excerptSpan };
  }
  return { provenance: "none", span: null };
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
