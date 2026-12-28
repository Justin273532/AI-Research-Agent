import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  prepareCitedMarkdown,
  resolveReceiptProvenance,
  sentenceBefore,
} from "../src/lib/evidence.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");

async function loadBundledComponent(entryRelativePath) {
  const scratchRoot = path.join(webDir, ".vite");
  fs.mkdirSync(scratchRoot, { recursive: true });
  const tmpDir = fs.mkdtempSync(path.join(scratchRoot, "ssr-"));
  const outFile = path.join(tmpDir, "bundle.mjs");
  try {
    await esbuild.build({
      entryPoints: [path.join(webDir, entryRelativePath)],
      bundle: true,
      format: "esm",
      platform: "node",
      jsx: "automatic",
      packages: "external",
      outfile: outFile,
    });
    return await import(pathToFileURL(outFile).href);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

function makeSource(overrides = {}) {
  return {
    source_id: "S1",
    url: "https://example.org/battery-study",
    title: "Battery Pilot Study",
    domain: "example.org",
    provider: "tavily",
    authority_tier: "primary_academic",
    published_date: "2025-05-01",
    full_text: "Full page body confirms laboratory cells achieved 400 Wh/kg in controlled tests.",
    excerpt: "Search excerpt notes pilot pack costs dropped below $75/kWh in manufacturing audits.",
    from_cache: false,
    word_count: 14,
    ...overrides,
  };
}

function makeClaim(overrides = {}) {
  return {
    claim_id: "C1",
    source_id: "S1",
    statement: "Cells achieved 400 Wh/kg.",
    verbatim_quote: "laboratory cells achieved 400 Wh/kg in controlled tests",
    quote_verified: true,
    published_date: "2025-05-01",
    topic_cluster: "Performance",
    authority_tier: "primary_academic",
    confidence: 0.9,
    verification_note: "",
    receipt_source: "full_text",
    ...overrides,
  };
}

test("resolveReceiptProvenance distinguishes full_text, excerpt, legacy, and unverified receipts", () => {
  const source = makeSource();

  // 1. Explicit full_text receipt highlights exact span in full_text
  const fullClaim = makeClaim({
    claim_id: "C1",
    verbatim_quote: "laboratory cells achieved 400 Wh/kg in controlled tests",
    receipt_source: "full_text",
  });
  const fullRes = resolveReceiptProvenance(fullClaim, source);
  assert.equal(fullRes.provenance, "full_text");
  assert.ok(fullRes.span !== null);
  assert.equal(source.full_text.slice(...fullRes.span), "laboratory cells achieved 400 Wh/kg in controlled tests");

  // 2. Explicit excerpt receipt highlights exact span in excerpt, even when full_text exists
  const excerptClaim = makeClaim({
    claim_id: "C2",
    verbatim_quote: "pilot pack costs dropped below $75/kWh in manufacturing audits",
    receipt_source: "excerpt",
  });
  const excerptRes = resolveReceiptProvenance(excerptClaim, source);
  assert.equal(excerptRes.provenance, "excerpt");
  assert.ok(excerptRes.span !== null);
  assert.equal(source.excerpt.slice(...excerptRes.span), "pilot pack costs dropped below $75/kWh in manufacturing audits");

  // 3. Explicit full_text receipt whose quote is missing from full_text MUST NOT silently fall back to excerpt
  const mislabeledClaim = makeClaim({
    claim_id: "C3",
    verbatim_quote: "pilot pack costs dropped below $75/kWh in manufacturing audits",
    receipt_source: "full_text",
  });
  assert.deepEqual(resolveReceiptProvenance(mislabeledClaim, source), { provenance: "none", span: null });

  // 4. Unverified claim MUST NEVER be upgraded even when quote string exists in full_text
  const unverifiedClaim = makeClaim({
    claim_id: "C4",
    quote_verified: false,
    receipt_source: "none",
  });
  assert.deepEqual(resolveReceiptProvenance(unverifiedClaim, source), { provenance: "none", span: null });

  // 5. Legacy claim (without receipt_source):
  // - If quote is in `full_text`, provenance is parked as `saved_text` (unknown), never upgraded to `full_text`.
  // - If quote is ONLY in `excerpt`, provenance is unambiguously `excerpt`.
  const legacyFull = makeClaim({ claim_id: "C5", receipt_source: undefined });
  const legacyFullRes = resolveReceiptProvenance(legacyFull, source);
  assert.equal(legacyFullRes.provenance, "saved_text");
  assert.ok(legacyFullRes.span !== null);

  const legacyExcerpt = makeClaim({
    claim_id: "C6",
    verbatim_quote: "pilot pack costs dropped below $75/kWh in manufacturing audits",
    receipt_source: undefined,
  });
  assert.equal(resolveReceiptProvenance(legacyExcerpt, source).provenance, "excerpt");

  const legacyUnverified = makeClaim({
    claim_id: "C7",
    quote_verified: false,
    receipt_source: undefined,
  });
  assert.deepEqual(resolveReceiptProvenance(legacyUnverified, source), { provenance: "none", span: null });

  // 6. Legacy >450-char snippet fallback where old manager wrote `excerpt = snippet.slice(0, 450)`
  // and `full_text = snippet` (620+ chars) with the verified quote past offset 450:
  // must NOT be misclassified as `full_text`; provenance is parked as `saved_text` with highlight preserved!
  const legacyLead =
    "Legacy search summary opening describing solid-state electrolyte benchmarks across pilot programs " +
    "with detailed laboratory cycling notes ".repeat(12);
  assert.ok(legacyLead.length > 520);
  const tailQuote = "independent audit confirmed pack costs fell below $75/kWh in Q1 trials";
  const legacySnippet620 = `${legacyLead}and ${tailQuote}.`;
  assert.ok(legacySnippet620.length > 600);
  const legacyLongFallbackSource = makeSource({
    full_text: legacySnippet620,
    excerpt: legacySnippet620.slice(0, 450),
  });
  assert.ok(legacySnippet620.indexOf(tailQuote) > 520);
  const legacyLongClaim = makeClaim({
    claim_id: "C8",
    verbatim_quote: tailQuote,
    quote_verified: true,
    receipt_source: undefined,
  });
  const legacyLongRes = resolveReceiptProvenance(legacyLongClaim, legacyLongFallbackSource);
  assert.equal(legacyLongRes.provenance, "saved_text");
  assert.ok(legacyLongRes.span !== null);
  assert.equal(legacySnippet620.slice(...legacyLongRes.span), tailQuote);
});

test("sentenceBefore preserves common abbreviations while respecting real sentence boundaries and cap", () => {
  const cases = [
    [
      "Dr. Smith showed 400 Wh/kg cells work [S1].",
      "Dr. Smith showed 400 Wh/kg cells work",
    ],
    [
      "In the U.S. market, EV sales rose 30% [S1].",
      "In the U.S. market, EV sales rose 30%",
    ],
    [
      "Solid-state packs (e.g. sulfide cells) exceeded 400 Wh/kg [S1].",
      "Solid-state packs (e.g. sulfide cells) exceeded 400 Wh/kg",
    ],
    [
      "See Fig. 2 and Ref. 4 for test results [S1].",
      "See Fig. 2 and Ref. 4 for test results",
    ],
    [
      "Benchmarks (i.e. lab prototypes vs. commercial packs) differ [S1].",
      "Benchmarks (i.e. lab prototypes vs. commercial packs) differ",
    ],
    [
      "In Jan. 2026, Toyota et al. reported 1,000 km range [S1].",
      "In Jan. 2026, Toyota et al. reported 1,000 km range",
    ],
    [
      "Costs fell from $100 per kWh. Meanwhile, Dr. Lee confirmed $75/kWh [S1].",
      "Meanwhile, Dr. Lee confirmed $75/kWh",
    ],
    [
      "Sales grew in the U.S. New factories opened in Feb. 2026 [S1].",
      "New factories opened in Feb. 2026",
    ],
    [
      "Solid-state batteries, etc. remain costly in 2026 [S1].",
      "Solid-state batteries, etc. remain costly in 2026",
    ],
    [
      "Dr. A. Smith cited p. 42 in the study [S1].",
      "Dr. A. Smith cited p. 42 in the study",
    ],
  ];

  for (const [md, expected] of cases) {
    const idx = md.indexOf("[S1]");
    assert.equal(sentenceBefore(md, idx), expected, md);
    const { refs } = prepareCitedMarkdown(md, new Set(["S1"]), "abbr");
    assert.equal(refs.get("abbr-0")?.sentence, expected, `prepareCitedMarkdown: ${md}`);
  }

  // Bounded lookback prevents unbounded context scans on giant paragraphs without sentence stops
  const giant = ("word ".repeat(300)) + "final metric 400 Wh/kg [S1]";
  const bounded = sentenceBefore(giant, giant.indexOf("[S1]"));
  assert.ok(bounded.length <= 500, `Expected bounded <= 500 chars, got ${bounded.length}`);
  assert.ok(bounded.endsWith("final metric 400 Wh/kg"));
  assert.ok(!bounded.startsWith("ord "), "Bounded lookback should not slice mid-word");
});

test("SourceDrawer labels excerpt-only receipts and highlights each receipt in its actual verified text", async () => {
  const { SourceDrawer } = await loadBundledComponent("src/components/SourceDrawer.tsx");
  const source = makeSource();
  const c1 = makeClaim({
    claim_id: "C1",
    statement: "Cells achieved 400 Wh/kg.",
    verbatim_quote: "laboratory cells achieved 400 Wh/kg in controlled tests",
    quote_verified: true,
    receipt_source: "full_text",
  });
  const c2 = makeClaim({
    claim_id: "C2",
    statement: "Pilot pack costs dropped below $75/kWh.",
    verbatim_quote: "pilot pack costs dropped below $75/kWh in manufacturing audits",
    quote_verified: true,
    receipt_source: "excerpt",
  });
  const c3 = makeClaim({
    claim_id: "C3",
    statement: "Unverified cost claim.",
    verbatim_quote: "costs fell to $10/kWh everywhere",
    quote_verified: false,
    receipt_source: "none",
    verification_note: "The quoted text could not be found in the source text or excerpt.",
  });

  const report = {
    run_id: "run_prov_test",
    topic: "Receipt provenance test",
    depth: "quick",
    created_at: "2026-01-01T00:00:00Z",
    executive_summary: "Summary [S1].",
    overall_consensus: 0.7,
    sections: [],
    sources: [source],
    evidence_graph: { claims: [c1, c2, c3], edges: [], conflicts: [], clusters: ["Performance"] },
    steps: [],
    metrics: {
      total_duration_ms: 10,
      llm_calls: 1,
      total_input_tokens: 10,
      total_output_tokens: 10,
      search_queries_total: 1,
      search_cache_hits: 0,
      page_cache_hits: 0,
      sources_collected: 1,
      claims_extracted: 3,
      claims_quote_verified: 2,
      conflicts_detected: 0,
      providers_used: [],
    },
    markdown: "",
  };

  const html = renderToStaticMarkup(
    React.createElement(SourceDrawer, {
      report,
      selectedSourceId: "S1",
      selectedClaimId: "C2",
      onSelect: () => {},
    })
  );

  // Explicit provenance labels present, and unverified claim is NOT upgraded
  assert.match(html, /Quote confirmed \(full text\)/);
  assert.match(html, /Quote confirmed \(excerpt only\)/);
  assert.match(html, /Needs checking/);
  assert.match(html, /Highlighted in full text below/);
  assert.match(html, /Highlighted in search excerpt below/);

  // Both sections rendered with each quote highlighted strictly in its actual verified text
  const excerptIdx = html.indexOf('data-receipt-section="excerpt"');
  const fullIdx = html.indexOf('data-receipt-section="full_text"');
  assert.ok(excerptIdx !== -1, "Expected excerpt receipt section");
  assert.ok(fullIdx !== -1, "Expected full_text receipt section");

  const excerptSectionHtml = html.slice(excerptIdx, fullIdx);
  const fullSectionHtml = html.slice(fullIdx);
  assert.match(excerptSectionHtml, /data-claim-id="C2"/);
  assert.doesNotMatch(excerptSectionHtml, /data-claim-id="C1"/);
  assert.match(fullSectionHtml, /data-claim-id="C1"/);
  assert.doesNotMatch(fullSectionHtml, /data-claim-id="C2"/);

  // Excerpt-only source (no full_text, e.g. failed fetch hydration fallback with >450-char snippet)
  // renders ONLY the excerpt section, never "Full page text" or "Quote confirmed (full text)".
  const longFallbackSnippet =
    "Search summary context explaining pilot solid-state battery testing across multiple sites " +
    "background measurement details ".repeat(14) +
    "and pilot pack costs dropped below $75/kWh in manufacturing audits.";
  const excerptOnlyReport = {
    ...report,
    sources: [makeSource({ full_text: "", excerpt: longFallbackSnippet })],
    evidence_graph: { ...report.evidence_graph, claims: [c2] },
  };
  const excerptOnlyHtml = renderToStaticMarkup(
    React.createElement(SourceDrawer, {
      report: excerptOnlyReport,
      selectedSourceId: "S1",
      selectedClaimId: "C2",
      onSelect: () => {},
    })
  );
  assert.match(excerptOnlyHtml, /Quote confirmed \(excerpt only\)/);
  assert.doesNotMatch(excerptOnlyHtml, /Quote confirmed \(full text\)/);
  assert.match(excerptOnlyHtml, /data-receipt-section="excerpt"/);
  assert.doesNotMatch(excerptOnlyHtml, /data-receipt-section="full_text"/);
  assert.match(excerptOnlyHtml, /Only a search excerpt was saved for this source/);
  assert.match(excerptOnlyHtml, /data-claim-id="C2"/);

  // Legacy >450-char snippet fallback (full_text = 620+ chars, excerpt = first 450 chars,
  // quote at offset >520, receipt_source omitted) renders provenance as unknown ("saved text")
  // WITHOUT misclaiming full text and WITHOUT dropping the highlight!
  const legacy620Lead =
    "Legacy search summary opening describing solid-state electrolyte benchmarks across pilot programs " +
    "with detailed laboratory cycling notes ".repeat(12);
  const legacyTailQuote = "pilot pack costs dropped below $75/kWh in manufacturing audits";
  const legacySnippet620 = `${legacy620Lead}and ${legacyTailQuote}.`;
  assert.ok(legacySnippet620.indexOf(legacyTailQuote) > 520);
  const legacy620Report = {
    ...report,
    sources: [
      makeSource({
        full_text: legacySnippet620,
        excerpt: legacySnippet620.slice(0, 450),
      }),
    ],
    evidence_graph: {
      ...report.evidence_graph,
      claims: [
        makeClaim({
          claim_id: "C9",
          statement: "Pilot pack costs dropped below $75/kWh.",
          verbatim_quote: legacyTailQuote,
          quote_verified: true,
          receipt_source: undefined,
        }),
      ],
    },
  };
  const legacyHtml = renderToStaticMarkup(
    React.createElement(SourceDrawer, {
      report: legacy620Report,
      selectedSourceId: "S1",
      selectedClaimId: "C9",
      onSelect: () => {},
    })
  );
  assert.match(legacyHtml, /Quote confirmed \(saved text · provenance unknown\)/);
  assert.doesNotMatch(legacyHtml, /Quote confirmed \(full text\)/);
  assert.match(legacyHtml, /data-receipt-section="saved_text"/);
  assert.doesNotMatch(legacyHtml, /data-receipt-section="full_text"/);
  assert.match(legacyHtml, /Saved source text \(provenance unknown\)/);
  assert.match(legacyHtml, /Highlighted in saved text below/);
  assert.match(legacyHtml, /data-claim-id="C9"/);

  // Unverified claim whose quote text exists in full_text (e.g. altered figure in statement)
  // must be clearly distinguished from verified highlights in full-text copy and claim badge.
  const unverifiedInFullText = makeClaim({
    claim_id: "C10",
    statement: "Cells achieved 600 Wh/kg.",
    verbatim_quote: "laboratory cells achieved 400 Wh/kg in controlled tests",
    quote_verified: false,
    receipt_source: "none",
    verification_note: "The summary mentions figures not found in the source: 600.",
  });
  const unverifiedFullReport = {
    ...report,
    sources: [makeSource()],
    evidence_graph: { ...report.evidence_graph, claims: [unverifiedInFullText] },
  };
  const unverifiedFullHtml = renderToStaticMarkup(
    React.createElement(SourceDrawer, {
      report: unverifiedFullReport,
      selectedSourceId: "S1",
      selectedClaimId: "C10",
      onSelect: () => {},
    })
  );
  assert.match(unverifiedFullHtml, /Needs checking/);
  assert.match(unverifiedFullHtml, /Unverified passage shown in full text below/);
  assert.match(unverifiedFullHtml, /Solid highlights mark verified quotes; dashed amber highlights mark unverified passages/);
  assert.match(unverifiedFullHtml, /is-unverified/);

  // Intro extract vs search snippet provenance must stay visibly distinct in both source list and reader
  const introSource = makeSource({
    source_id: "S1",
    title: "Solid-state battery — Wikipedia",
    provider: "wikipedia",
    full_text: "",
    excerpt: "Article intro notes pilot pack costs dropped below $75/kWh in manufacturing audits.",
    content_kind: "intro_extract",
  });
  const snippetSource = makeSource({
    source_id: "S2",
    title: "EV battery — Wikipedia",
    provider: "wikipedia",
    full_text: "",
    excerpt: "Search snippet mentions pilot pack costs dropped below $75/kWh in manufacturing audits.",
    content_kind: "search_snippet",
  });
  const snippetClaim = makeClaim({
    claim_id: "C11",
    source_id: "S2",
    verbatim_quote: "pilot pack costs dropped below $75/kWh in manufacturing audits",
    quote_verified: true,
    receipt_source: "excerpt",
  });
  const introVsSnippetReport = {
    ...report,
    sources: [introSource, snippetSource],
    evidence_graph: { ...report.evidence_graph, claims: [c2, snippetClaim] },
  };

  const listHtml = renderToStaticMarkup(
    React.createElement(SourceDrawer, {
      report: introVsSnippetReport,
      selectedSourceId: null,
      selectedClaimId: null,
      onSelect: () => {},
    })
  );
  assert.match(listHtml, /· Intro extract/);
  assert.match(listHtml, /· Search snippet/);

  const introReaderHtml = renderToStaticMarkup(
    React.createElement(SourceDrawer, {
      report: introVsSnippetReport,
      selectedSourceId: "S1",
      selectedClaimId: "C2",
      onSelect: () => {},
    })
  );
  assert.match(introReaderHtml, /Intro extract/);
  assert.match(introReaderHtml, /Quote confirmed \(intro extract\)/);
  assert.match(introReaderHtml, /Article intro extract \(partial\)/);
  assert.match(introReaderHtml, /Highlighted in intro extract below/);
  assert.doesNotMatch(introReaderHtml, /Search excerpt \(partial snippet\)/);
  assert.doesNotMatch(introReaderHtml, /Quote confirmed \(full text\)/);

  const snippetReaderHtml = renderToStaticMarkup(
    React.createElement(SourceDrawer, {
      report: introVsSnippetReport,
      selectedSourceId: "S2",
      selectedClaimId: "C11",
      onSelect: () => {},
    })
  );
  assert.match(snippetReaderHtml, /Search snippet/);
  assert.match(snippetReaderHtml, /Quote confirmed \(excerpt only\)/);
  assert.match(snippetReaderHtml, /Search excerpt \(partial snippet\)/);
  assert.doesNotMatch(snippetReaderHtml, /Article intro extract \(partial\)/);
  assert.doesNotMatch(snippetReaderHtml, /Quote confirmed \(intro extract\)/);

  // Mixed source (full_text retrieved -> content_kind="full_page", while excerpt came from
  // a Wikipedia intro -> excerpt_kind="intro_extract"): an excerpt-only quote must still keep
  // the intro extract label rather than degrading to generic search excerpt!
  const mixedIntroSource = makeSource({
    source_id: "S1",
    title: "Solid-state battery — Wikipedia",
    provider: "wikipedia",
    full_text: "Full page body confirms laboratory cells achieved 400 Wh/kg in controlled tests across multiple automotive pilot lines.",
    excerpt: "Intro summary notes pilot pack costs dropped below $75/kWh in manufacturing audits before scale-up.",
    content_kind: "full_page",
    excerpt_kind: "intro_extract",
  });
  const mixedReport = {
    ...report,
    sources: [mixedIntroSource],
    evidence_graph: { ...report.evidence_graph, claims: [c1, c2] },
  };
  const mixedHtml = renderToStaticMarkup(
    React.createElement(SourceDrawer, {
      report: mixedReport,
      selectedSourceId: "S1",
      selectedClaimId: "C2",
      onSelect: () => {},
    })
  );
  assert.match(mixedHtml, /Quote confirmed \(full text\)/);
  assert.match(mixedHtml, /Quote confirmed \(intro extract\)/);
  assert.match(mixedHtml, /Article intro extract \(partial\)/);
  assert.match(mixedHtml, /Highlighted in intro extract below/);
  assert.match(mixedHtml, /verified only in the article intro extract, not in the full page text/);
  assert.match(mixedHtml, /Full page text/);
  assert.doesNotMatch(mixedHtml, /Search excerpt \(partial snippet\)/);
  assert.doesNotMatch(mixedHtml, /Quote confirmed \(excerpt only\)/);
});
