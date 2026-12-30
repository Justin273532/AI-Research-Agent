import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  createReportSectionDisclosureState,
  resolveReportOpenSections,
  toggleReportSectionDisclosure,
} from "../src/lib/report-layout.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");
const repoDir = path.resolve(webDir, "..");

async function loadBundledReportViewer() {
  const scratchRoot = path.join(webDir, ".vite");
  fs.mkdirSync(scratchRoot, { recursive: true });
  const tmpDir = fs.mkdtempSync(path.join(scratchRoot, "ssr-report-"));
  const outFile = path.join(tmpDir, "bundle.mjs");
  try {
    await esbuild.build({
      entryPoints: [path.join(webDir, "src/components/ReportViewer.tsx")],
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

function makeWideReport(runId) {
  const wideCodeLine = `const VERY_LONG_CONFIGURATION_IDENTIFIER = "${"x".repeat(140)}";`;
  const wideTable = [
    "| ColumnOneHeader | ColumnTwoHeader | ColumnThreeHeader | ColumnFourHeader | ColumnFiveHeader | ColumnSixHeader |",
    "| --- | --- | --- | --- | --- | --- |",
    "| value_alpha_001 | value_beta_002 | value_gamma_003 | value_delta_004 | value_epsilon_005 | value_zeta_006 |",
  ].join("\n");

  return {
    run_id: runId,
    topic: `Synthetic Narrow-Viewport Report (${runId}) with SUPER_LONG_UNBROKEN_TOKEN_${"Z".repeat(48)}`,
    depth: "standard",
    created_at: "2026-12-30T00:00:00Z",
    executive_summary: `Inline identifier \`${"UNBROKEN_INLINE_TOKEN_".repeat(4)}\` with citation [S1].`,
    overall_consensus: 0.9,
    sections: [
      {
        section_id: "sec_1",
        heading: "Wide Code and Wide Table Section",
        content_markdown: `\`\`\`ts\n${wideCodeLine}\n\`\`\`\n\n${wideTable}\n\nSee [S1].`,
        source_ids: ["S1"],
        claim_ids: ["C1"],
        consensus_score: 0.9,
        contested: false,
      },
    ],
    sources: [
      {
        source_id: "S1",
        url: "https://example.org/long/path/report",
        title: "Example Source Title",
        domain: "example.org",
        source_type: "web",
        authority_tier: "PRIMARY_ACADEMIC",
        authority_score: 0.95,
        excerpt: "Confirmed quote excerpt.",
        full_text: "Confirmed quote excerpt.",
        published_date: "2026-01-15",
        date_provenance: "published",
        retrieved_at: "2026-12-30T00:00:00Z",
      },
    ],
    evidence_graph: {
      claims: [
        {
          claim_id: "C1",
          statement: "Confirmed finding.",
          source_id: "S1",
          verbatim_quote: "Confirmed quote excerpt.",
          quote_verified: true,
          receipt_source: "full_text",
          topic_cluster: "Core",
          confidence: 0.9,
          stance: "support",
        },
      ],
      edges: [],
      conflicts: [
        {
          conflict_id: "K1",
          topic: "Long conflict topic",
          claim_a_ids: ["C1"],
          claim_b_ids: [],
          side_a_summary: "View A",
          side_b_summary: "View B",
          conflict_type: "unresolved_debate",
          explanation: `Explanation with ${"LONG_UNBROKEN_EXPLANATION_IDENTIFIER_".repeat(5)}`,
          resolution_verdict: `Verdict with ${"LONG_UNBROKEN_VERDICT_IDENTIFIER_".repeat(5)}`,
          tie_breaker_query: null,
          resolved: true,
        },
      ],
      clusters: ["Core"],
    },
    steps: [],
    metrics: {
      total_duration_ms: 1200,
      llm_calls: 2,
      total_input_tokens: 100,
      total_output_tokens: 80,
      search_queries_total: 1,
      search_cache_hits: 0,
      page_cache_hits: 0,
      sources_collected: 1,
      claims_extracted: 1,
      claims_quote_verified: 1,
      conflicts_detected: 0,
      providers_used: ["mock"],
    },
    markdown: "",
  };
}

test("report section disclosure state preserves same-report toggles and resets across run_id changes", () => {
  let state = createReportSectionDisclosureState("run_alpha");
  assert.deepEqual(resolveReportOpenSections(state, "run_alpha"), {});

  // Opening sec_1 on run_alpha is preserved for same-report interactions
  state = toggleReportSectionDisclosure(state, "run_alpha", "sec_1");
  assert.equal(resolveReportOpenSections(state, "run_alpha").sec_1, true);

  // Switching to run_beta (which also has sec_1) resets disclosure cleanly
  assert.deepEqual(resolveReportOpenSections(state, "run_beta"), {});

  // Toggling sec_2 on run_beta never carries over sec_1 from run_alpha
  state = toggleReportSectionDisclosure(state, "run_beta", "sec_2");
  assert.equal(state.runId, "run_beta");
  assert.deepEqual(resolveReportOpenSections(state, "run_beta"), { sec_2: true });
  assert.equal(resolveReportOpenSections(state, "run_beta").sec_1, undefined);
});

test("ReportViewer renders scrollable table/code wrappers and containment classes for 320px viewports", async () => {
  const { ReportViewer } = await loadBundledReportViewer();
  const html = renderToStaticMarkup(
    React.createElement(ReportViewer, {
      report: makeWideReport("run_wide_1"),
      selectedSourceId: null,
      onOpenSource: () => {},
      onRerun: () => {},
      onToast: () => {},
    })
  );

  // Scrollable table wrapper + keyboard focusable pre block
  assert.match(html, /class="prose-table-wrap"[^>]*role="region"[^>]*aria-label="Scrollable table"[^>]*tabIndex="0"/i);
  assert.match(html, /<pre[^>]*tabIndex="0"[^>]*aria-label="Code block"/i);
  // Root article and headings carry min-w-0 / break-words containment
  assert.match(html, /<article[^>]*class="[^"]*min-w-0[^"]*"/);
  assert.match(html, /<h1[^>]*class="[^"]*break-words[^"]*"/);
  // ConflictCard Why they differ and Takeaway containers wrap long unbroken tokens via overflow-wrap: anywhere
  assert.match(html, /overflow-wrap:anywhere[^>]*>[\s\S]*?Why they differ:/);
  assert.match(html, /overflow-wrap:anywhere[^>]*>[\s\S]*?Takeaway:/);
  // Section disclosure starts collapsed
  assert.match(html, /aria-expanded="false"/);
});

function extractMediaPrintBlocks(cssText) {
  const blocks = [];
  const pattern = /@media\s+print\s*\{/g;
  let match;
  while ((match = pattern.exec(cssText)) !== null) {
    let depth = 1;
    let cursor = match.index + match[0].length;
    const start = cursor;
    while (cursor < cssText.length && depth > 0) {
      if (cssText[cursor] === "{") depth += 1;
      else if (cssText[cursor] === "}") depth -= 1;
      cursor += 1;
    }
    blocks.push(cssText.slice(start, cursor - 1));
  }
  return blocks.join("\n");
}

test("CSS enforces local overflow scrolling for wide code/tables, min-w-0 grid containment, and valid card-lift styling", () => {
  const css = fs.readFileSync(path.join(webDir, "src/index.css"), "utf8");
  assert.match(css, /\.prose-report\s*\{[^}]*min-width:\s*0;[^}]*max-width:\s*100%;/);
  assert.match(css, /\.prose-report\s+pre\s*\{[^}]*max-width:\s*100%;[^}]*overflow-x:\s*auto;/);
  assert.match(css, /\.prose-table-wrap\s*\{[^}]*max-width:\s*100%;[^}]*overflow-x:\s*auto;/);
  assert.match(css, /\.prose-report\s+:not\(pre\)\s*>\s*code\s*\{[^}]*overflow-wrap:\s*anywhere;/);
  assert.match(css, /\.card-lift-surface:hover/);

  // Print CSS wraps wide table cells cleanly so Print/PDF never scales down the entire report,
  // while screen-mode table scrolling stays untouched.
  const sourcePrintCss = extractMediaPrintBlocks(css);
  assert.match(sourcePrintCss, /\.prose-report\s+th,\s*\.prose-report\s+td\s*\{[^}]*overflow-wrap:\s*anywhere;/);
  const sourceScreenCss = css.replace(sourcePrintCss, "");
  assert.doesNotMatch(sourceScreenCss, /\.prose-report\s+th,\s*\.prose-report\s+td\s*\{[^}]*overflow-wrap:\s*anywhere;/);

  // App.tsx keys ReportViewer by run_id and sets min-w-0 on report grid column
  const appSrc = fs.readFileSync(path.join(webDir, "src/App.tsx"), "utf8");
  assert.match(appSrc, /<ReportViewer[\s\S]*?key=\{reportForRoute\.run_id\}/);
  assert.match(appSrc, /id="mobile-panel-report"[\s\S]*?min-w-0/);

  // HistoryView & SourceDrawer no longer leave orphaned card-lift-target classes without card-lift-surface
  const historySrc = fs.readFileSync(path.join(webDir, "src/components/HistoryView.tsx"), "utf8");
  const drawerSrc = fs.readFileSync(path.join(webDir, "src/components/SourceDrawer.tsx"), "utf8");
  assert.doesNotMatch(historySrc, /card-lift-target/);
  assert.doesNotMatch(drawerSrc, /card-lift-target/);
  assert.match(historySrc, /card-lift-surface/);
  assert.match(drawerSrc, /card-lift-surface/);

  // Packaged static CSS & JS bundles include the responsive table/code wrappers and print table wrapping
  const assetsDir = path.join(repoDir, "src", "evidentia", "api", "static", "assets");
  const cssFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".css"));
  const jsFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".js"));
  const builtCss = cssFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");
  const builtJs = jsFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");
  assert.match(builtCss, /\.prose-table-wrap/);
  const builtPrintCss = extractMediaPrintBlocks(builtCss);
  assert.match(builtPrintCss, /\.prose-report th,\.prose-report td\{overflow-wrap:anywhere\}/);
  assert.match(builtJs, /prose-table-wrap/);
  assert.match(builtJs, /Scrollable table/);
});
