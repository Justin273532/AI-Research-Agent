import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { isSameUrlText, safeHttpUrl } from "../src/lib/labels.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");
const repoRoot = path.resolve(webDir, "..");
const packagedAssetsDir = path.join(repoRoot, "src", "evidentia", "api", "static", "assets");

test("safeHttpUrl permits only credential-free http(s) URLs without control characters", () => {
  assert.equal(safeHttpUrl("https://arxiv.org/abs/2501.00001"), "https://arxiv.org/abs/2501.00001");
  assert.equal(safeHttpUrl("  http://example.com/a?x=1  "), "http://example.com/a?x=1");

  for (const bad of [
    "",
    "   ",
    "javascript:alert(1)",
    "JAVASCRIPT:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "vbscript:msgbox(1)",
    "file:///etc/passwd",
    "blob:https://example.com/123",
    "https://user:pass@example.com/secret",
    "https://user@example.com/secret",
    "https://example.com/a\nb",
    "https://example.com/a\rb",
    "https://example.com/a\x00b",
    "/relative/path",
    "not a url",
  ]) {
    assert.equal(safeHttpUrl(bad), null, `Should reject URL: ${JSON.stringify(bad)}`);
  }
});

test("isSameUrlText distinguishes raw URL labels from descriptive link text", () => {
  assert.equal(isSameUrlText("https://example.com/", "https://example.com/"), true);
  assert.equal(isSameUrlText("https://example.com", "https://example.com/"), true);
  assert.equal(isSameUrlText("Read the study", "https://example.com/study"), false);
  assert.equal(isSameUrlText("", "https://example.com/"), false);
});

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

test("ReportViewer print sources sanitize unsafe URLs and prevent duplicate URL expansion", async () => {
  const { ReportViewer } = await loadBundledComponent("src/components/ReportViewer.tsx");

  const report = {
    run_id: "run_print1",
    topic: "Print link safety test",
    depth: "quick",
    created_at: "2026-12-27T10:00:00Z",
    executive_summary:
      "See [Descriptive link](https://example.org/study), bare https://example.org/bare, and [Unsafe](javascript:alert(1)) [S1].",
    overall_consensus: 0.9,
    sections: [
      {
        section_id: "SEC1",
        heading: "Findings",
        content_markdown: "Primary evidence [S1] and secondary note [S2].",
        source_ids: ["S1", "S2"],
        claim_ids: ["C1"],
        consensus_score: 0.9,
        contested: false,
      },
    ],
    sources: [
      {
        source_id: "S1",
        url: "https://arxiv.org/abs/2501.00001",
        title: "Safe HTTPS Paper",
        domain: "arxiv.org",
        provider: "arxiv",
        authority_tier: "primary_academic",
        published_date: "2025-01-15",
        excerpt: "Excerpt",
        full_text: "Full text",
        word_count: 100,
        from_cache: false,
      },
      {
        source_id: "S2",
        url: "http://example.com/report",
        title: "Safe HTTP Report",
        domain: "example.com",
        provider: "duckduckgo",
        authority_tier: "general_web",
        published_date: null,
        excerpt: "Excerpt",
        full_text: "Full text",
        word_count: 80,
        from_cache: false,
      },
      {
        source_id: "S3",
        url: "javascript:alert(1)",
        title: "Injected JS Source",
        domain: "invalid",
        provider: "duckduckgo",
        authority_tier: "general_web",
        published_date: null,
        excerpt: "",
        full_text: "",
        word_count: 0,
        from_cache: false,
      },
      {
        source_id: "S4",
        url: "data:text/html,<script>alert(1)</script>",
        title: "Injected Data Source",
        domain: "invalid",
        provider: "duckduckgo",
        authority_tier: "general_web",
        published_date: null,
        excerpt: "",
        full_text: "",
        word_count: 0,
        from_cache: false,
      },
      {
        source_id: "S5",
        url: "file:///etc/passwd",
        title: "Local File Source",
        domain: "local",
        provider: "duckduckgo",
        authority_tier: "general_web",
        published_date: null,
        excerpt: "",
        full_text: "",
        word_count: 0,
        from_cache: false,
      },
      {
        source_id: "S6",
        url: "https://user:pass@example.com/private",
        title: "Credentialed Source",
        domain: "example.com",
        provider: "duckduckgo",
        authority_tier: "general_web",
        published_date: null,
        excerpt: "",
        full_text: "",
        word_count: 0,
        from_cache: false,
      },
      {
        source_id: "S7",
        url: "not-a-valid-url",
        title: "Malformed Source",
        domain: "unknown",
        provider: "duckduckgo",
        authority_tier: "general_web",
        published_date: null,
        excerpt: "",
        full_text: "",
        word_count: 0,
        from_cache: false,
      },
    ],
    evidence_graph: {
      claims: [
        {
          claim_id: "C1",
          source_id: "S1",
          statement: "Primary finding",
          verbatim_quote: "Full text",
          quote_verified: true,
          verification_note: "",
          topic_cluster: "Core",
          authority_tier: "primary_academic",
          confidence: 0.9,
        },
      ],
      edges: [],
      conflicts: [],
    },
    steps: [],
    metrics: {
      total_duration_ms: 1000,
      llm_calls: 1,
      total_input_tokens: 10,
      total_output_tokens: 10,
      search_queries_total: 1,
      search_cache_hits: 0,
      page_cache_hits: 0,
      sources_collected: 7,
      claims_extracted: 1,
      claims_quote_verified: 1,
      conflicts_detected: 0,
      providers_used: ["mock"],
    },
    markdown: "",
  };

  const html = renderToStaticMarkup(
    React.createElement(ReportViewer, {
      report,
      selectedSourceId: null,
      onOpenSource: () => {},
      onRerun: () => {},
      onToast: () => {},
    })
  );

  // Extract the print-only sources section
  const printSectionMatch = html.match(/<section class="hidden print:block[^"]*">[\s\S]*?<\/section>/);
  assert.ok(printSectionMatch, "Expected print sources section in rendered ReportViewer HTML");
  const printHtml = printSectionMatch[0];

  // Only the two valid http(s) URLs become clickable anchors, both with no-print-url and rel=noopener noreferrer
  const printLinks = [...printHtml.matchAll(/<a\b([^>]*)>([\s\S]*?)<\/a>/g)];
  assert.equal(printLinks.length, 2, `Expected exactly 2 clickable print links, got: ${printHtml}`);
  for (const [, attrs, text] of printLinks) {
    assert.match(attrs, /\btarget="_blank"/);
    assert.match(attrs, /\brel="noopener noreferrer"/);
    assert.match(attrs, /\bno-print-url\b/);
    assert.match(text, /^https?:\/\//);
  }

  // Unsafe and malformed destinations must never become clickable hrefs anywhere in the report
  assert.doesNotMatch(html, /href="(?:javascript:|data:|file:|https:\/\/user:pass|not-a-valid-url)/i);
  // Invalid destinations remain rendered as inert text in the print source list
  assert.match(printHtml, /<span[^>]*>javascript:alert\(1\)<\/span>/);
  assert.match(printHtml, /<span[^>]*>file:\/\/\/etc\/passwd<\/span>/);
  assert.match(printHtml, /<span[^>]*>not-a-valid-url<\/span>/);

  // Screen/prose links: descriptive link expands on print (no no-print-url), bare autolink does not duplicate
  assert.match(html, /<a href="https:\/\/example\.org\/study" target="_blank" rel="noopener noreferrer" class="prose-link">Descriptive link<\/a>/);
  assert.match(html, /<a href="https:\/\/example\.org\/bare" target="_blank" rel="noopener noreferrer" class="prose-link no-print-url">https:\/\/example\.org\/bare<\/a>/);
  assert.match(html, /<span>Unsafe<\/span>/);
});

test("print CSS excludes no-print-url links from duplicate ::after expansion in source and packaged bundle", () => {
  const sourceCss = fs.readFileSync(path.join(webDir, "src", "index.css"), "utf8");
  assert.match(sourceCss, /a\[href\^="http"\]:not\(\.no-print-url\)::after/);
  assert.match(sourceCss, /\.no-print-url::after\s*\{\s*content:\s*none\s*!important;/);

  const builtCssFiles = fs.readdirSync(packagedAssetsDir).filter((f) => f.endsWith(".css"));
  assert.ok(builtCssFiles.length >= 1, "Expected compiled CSS file in packaged assets");
  const builtCss = builtCssFiles.map((f) => fs.readFileSync(path.join(packagedAssetsDir, f), "utf8")).join("\n");
  assert.match(builtCss, /a\[href\^=["']?http["']?\]:not\(\.no-print-url\)::?after/);
  assert.match(builtCss, /\.no-print-url::?after\s*\{\s*content:\s*none\s*!important/);
});
