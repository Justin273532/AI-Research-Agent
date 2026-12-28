import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { extractInlineCitations, prepareCitedMarkdown } from "../src/lib/evidence.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");
const sharedCitationFixtures = JSON.parse(
  fs.readFileSync(new URL("../../tests/fixtures/mixed_citation_fixtures.json", import.meta.url), "utf8")
);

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

test("shared mixed citation fixtures match backend extraction and prepareCitedMarkdown parity", () => {
  const valid = new Set(sharedCitationFixtures.valid_source_ids);

  for (const tc of sharedCitationFixtures.cases) {
    assert.deepEqual(extractInlineCitations(tc.text), tc.expected_extracted, `${tc.name}: extract`);

    const { markdown, refs } = prepareCitedMarkdown(tc.text, valid, "k");
    assert.equal(markdown, tc.expected_ui_markdown, `${tc.name}: markdown`);
    const actualRefs = [...refs.values()].map((r) => ({ sourceId: r.sourceId, valid: r.valid }));
    assert.deepEqual(actualRefs, tc.expected_ui_refs, `${tc.name}: refs`);
  }
});

test("CitedMarkdown renders mixed citations as chips, flags invalid S99, strips claim-only, and preserves code", async () => {
  const { CitedMarkdown } = await loadBundledComponent("src/components/CitedMarkdown.tsx");
  const report = {
    run_id: "run_mixed_cite",
    topic: "Mixed Citation Render",
    depth: "quick",
    created_at: "2026-01-01T00:00:00Z",
    executive_summary: "",
    overall_consensus: 0.8,
    sections: [],
    sources: [
      {
        source_id: "S1",
        url: "https://example.org/study",
        title: "Battery Study",
        domain: "example.org",
        provider: "tavily",
        authority_tier: "primary_academic",
        published_date: "2025-05-01",
        excerpt: "Excerpt text.",
        full_text: "Cells reached 400 Wh/kg in lab tests.",
        from_cache: false,
        word_count: 8,
      },
    ],
    evidence_graph: {
      claims: [
        {
          claim_id: "C1",
          source_id: "S1",
          statement: "Cells reached 400 Wh/kg.",
          verbatim_quote: "Cells reached 400 Wh/kg in lab tests",
          quote_verified: true,
          receipt_source: "full_text",
          published_date: "2025-05-01",
          topic_cluster: "Core",
          authority_tier: "primary_academic",
          confidence: 0.9,
        },
      ],
      edges: [],
      conflicts: [],
      clusters: ["Core"],
    },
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
      claims_extracted: 1,
      claims_quote_verified: 1,
      conflicts_detected: 0,
      providers_used: [],
    },
    markdown: "",
  };

  const html = renderToStaticMarkup(
    React.createElement(CitedMarkdown, {
      text: "Density rose [S1, C1] while bad [S99, C2] and claim-only [C3; C4] and code `[S1, C5]` stayed literal.",
      report,
      blockKey: "sec1",
      sectionClaimIds: ["C1"],
      onOpenSource: () => {},
    })
  );

  // Valid S1 from [S1, C1] becomes interactive chip "1"
  assert.match(html, /class="cite-chip[^"]*"[^>]*>1<\/button>/);
  // Invalid S99 from [S99, C2] renders missing citation marker "?"
  assert.match(html, /class="cite-missing"[^>]*>\?<\/span>/);
  // Claim-only [C3; C4] and mixed C1/C2 do not appear in prose
  assert.doesNotMatch(html, /\[C3/);
  assert.doesNotMatch(html, /\[S1, C1\]/);
  assert.doesNotMatch(html, /\[S99, C2\]/);
  // Inline code `[S1, C5]` stays literal inside <code>
  assert.match(html, /<code>\[S1, C5\]<\/code>/);
});

test("CitedMarkdown preserves indented/blockquoted code, renders reference links, and flags citations after escaped backticks", async () => {
  const { CitedMarkdown } = await loadBundledComponent("src/components/CitedMarkdown.tsx");
  const report = {
    run_id: "run_md_blockers",
    topic: "Markdown Edge Cases",
    depth: "quick",
    created_at: "2026-01-01T00:00:00Z",
    executive_summary: "",
    overall_consensus: 0.8,
    sections: [],
    sources: [
      {
        source_id: "S1",
        url: "https://example.org/study",
        title: "Battery Study",
        domain: "example.org",
        provider: "tavily",
        authority_tier: "primary_academic",
        published_date: "2025-05-01",
        excerpt: "Excerpt text.",
        full_text: "Cells reached 400 Wh/kg in lab tests.",
        from_cache: false,
        word_count: 8,
      },
    ],
    evidence_graph: { claims: [], edges: [], conflicts: [], clusters: [] },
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
      claims_extracted: 0,
      claims_quote_verified: 0,
      conflicts_detected: 0,
      providers_used: [],
    },
    markdown: "",
  };

  // 1. Indented code and blockquoted fenced/indented code stay literal with no injected citation links
  const codeMd = [
    "Intro [S1].",
    "",
    "    values = [S99, C2]",
    "",
    "> ```python",
    "> quoted = [S88, C3]",
    "> ```",
    ">",
    ">     bq_indented = [S77, C4]",
  ].join("\n");
  const codeHtml = renderToStaticMarkup(
    React.createElement(CitedMarkdown, {
      text: codeMd,
      report,
      blockKey: "codeblock",
      onOpenSource: () => {},
    })
  );
  assert.match(codeHtml, /class="cite-chip[^"]*"[^>]*>1<\/button>/);
  assert.match(codeHtml, /<code>values = \[S99, C2\]\n<\/code>/);
  assert.match(codeHtml, /<code class="language-python">quoted = \[S88, C3\]\n<\/code>/);
  assert.match(codeHtml, /<code>bq_indented = \[S77, C4\]\n<\/code>/);
  assert.doesNotMatch(codeHtml, /#cite-/);
  assert.doesNotMatch(codeHtml, /cite-missing/);

  // 2. Reference-style Markdown link `[guide][S1]` renders as a normal external link, NOT a citation chip
  const refMd = "Read the [guide][S1].\n\n[S1]: https://example.org/guide";
  const refHtml = renderToStaticMarkup(
    React.createElement(CitedMarkdown, {
      text: refMd,
      report,
      blockKey: "reflink",
      onOpenSource: () => {},
    })
  );
  assert.match(refHtml, /<a[^>]*href="https:\/\/example\.org\/guide"[^>]*>guide<\/a>/);
  assert.doesNotMatch(refHtml, /cite-chip/);
  assert.doesNotMatch(refHtml, /cite-missing/);

  // 3. Escaped backticks do NOT hide invalid `[S99]` from being flagged as missing
  const escapedMd = "Literal \\`not code\\` [S99, C2] and `code\\` [S88].";
  const escapedHtml = renderToStaticMarkup(
    React.createElement(CitedMarkdown, {
      text: escapedMd,
      report,
      blockKey: "escaped",
      onOpenSource: () => {},
    })
  );
  const missingMatches = escapedHtml.match(/class="cite-missing"[^>]*>\?<\/span>/g) || [];
  assert.equal(missingMatches.length, 2);
  assert.match(escapedHtml, /<code>code\\<\/code>/);
});
