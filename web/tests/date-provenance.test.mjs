import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { formatDateShort, formatSourceDate } from "../src/lib/labels.ts";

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

test("formatDateShort and formatSourceDate reject impossible calendar dates without rollover", () => {
  for (const invalid of [
    "2025-02-31",
    "2025/02/31",
    "2025-2-31",
    "2025.02.31",
    "Feb 31, 2025",
    "2023-02-29",
    "2023/02/29",
    "2023-2-29",
    "Feb 29, 2023",
    "1900-02-29",
    "2025-04-31",
    "2025-13-01",
    "2025-02-31T10:00:00Z",
    "2025-03-04T25:00:00Z",
    "2025-02/10",
    "not-a-date",
    "",
    null,
    undefined,
  ]) {
    assert.equal(formatDateShort(invalid), "", `Expected empty string for ${String(invalid)}`);
    assert.equal(formatSourceDate(invalid, "published"), "");
  }

  // Supported historical range (1900..current_year+1) is enforced for source dates
  const fixedNow = new Date("2026-06-01T12:00:00Z");
  assert.equal(formatSourceDate("1850-01-01", "published", fixedNow), "");
  assert.equal(formatSourceDate("1899-12-31", "published", fixedNow), "");
  assert.equal(formatSourceDate("2028-01-01", "published", fixedNow), "");
  assert.match(formatSourceDate("1900-01-01", "published", fixedNow), /^Published .*1900$/);
  assert.match(formatSourceDate("2027-12-31", "published", fixedNow), /^Published .*2027$/);

  assert.ok(formatDateShort("2024-02-29").includes("2024"));
  assert.ok(formatDateShort("2024/02/09").includes("2024"));
  assert.ok(formatDateShort("2000-02-29").includes("2000"));
  assert.ok(formatDateShort("1950-06-15").includes("1950"));
  assert.ok(formatDateShort("2025-03").includes("2025"));

  assert.match(formatSourceDate("2024-02-29", "published", fixedNow), /^Published /);
  assert.match(formatSourceDate("2025-03-05", "modified", fixedNow), /^Updated /);
  assert.match(formatSourceDate("2023-01-15", "created", fixedNow), /^Created /);
  assert.match(formatSourceDate("2023-07-01", "unknown", fixedNow), /^Date /);
  assert.match(formatSourceDate("2023-07-01", null, fixedNow), /^Date /);
});

test("SourceDrawer and ReportViewer preserve date provenance labels and omit invalid legacy dates", async () => {
  const { SourceDrawer } = await loadBundledComponent("src/components/SourceDrawer.tsx");
  const { ReportViewer } = await loadBundledComponent("src/components/ReportViewer.tsx");

  const sources = [
    {
      source_id: "S1",
      url: "https://example.org/pub",
      title: "Published Study",
      domain: "example.org",
      provider: "arxiv",
      authority_tier: "primary_academic",
      published_date: "1950-06-15",
      date_provenance: "published",
      excerpt: "Archival excerpt.",
      full_text: "Archival full text body for study.",
      from_cache: false,
      word_count: 6,
    },
    {
      source_id: "S2",
      url: "https://example.org/mod",
      title: "Updated Brief",
      domain: "example.org",
      provider: "duckduckgo",
      authority_tier: "established_media",
      published_date: "2025-03-05",
      date_provenance: "modified",
      excerpt: "Updated brief excerpt.",
      full_text: "Updated brief full text body.",
      from_cache: false,
      word_count: 5,
    },
    {
      source_id: "S3",
      url: "https://example.org/created",
      title: "PDF Report",
      domain: "example.org",
      provider: "tavily",
      authority_tier: "official_primary",
      published_date: "2024-02-29",
      date_provenance: "created",
      excerpt: "PDF excerpt.",
      full_text: "PDF full text body.",
      from_cache: false,
      word_count: 4,
    },
    {
      source_id: "S4",
      url: "https://example.org/bad-legacy",
      title: "Legacy Invalid Date",
      domain: "example.org",
      provider: "tavily",
      authority_tier: "general_web",
      published_date: "2025-02-31",
      date_provenance: null,
      excerpt: "Legacy excerpt.",
      full_text: "Legacy full text body.",
      from_cache: false,
      word_count: 4,
    },
    {
      source_id: "S5",
      url: "https://example.org/bad-slash",
      title: "Slash Invalid Date",
      domain: "example.org",
      provider: "tavily",
      authority_tier: "general_web",
      published_date: "2025/02/31",
      date_provenance: "published",
      excerpt: "Slash invalid excerpt.",
      full_text: "Slash invalid full text body.",
      from_cache: false,
      word_count: 4,
    },
    {
      source_id: "S6",
      url: "https://example.org/bad-short-month",
      title: "Unpadded Invalid Date",
      domain: "example.org",
      provider: "tavily",
      authority_tier: "general_web",
      published_date: "2025-2-31",
      date_provenance: "published",
      excerpt: "Unpadded invalid excerpt.",
      full_text: "Unpadded invalid full text body.",
      from_cache: false,
      word_count: 4,
    },
    {
      source_id: "S7",
      url: "https://example.org/bad-month-name",
      title: "Month Name Invalid Date",
      domain: "example.org",
      provider: "tavily",
      authority_tier: "general_web",
      published_date: "Feb 31, 2025",
      date_provenance: "published",
      excerpt: "Month name invalid excerpt.",
      full_text: "Month name invalid full text body.",
      from_cache: false,
      word_count: 4,
    },
  ];

  const report = {
    run_id: "run_ui_dates",
    topic: "Date Provenance UI",
    depth: "quick",
    created_at: "2026-06-01T12:00:00Z",
    executive_summary: "Overview [S1][S2][S3][S4].",
    sections: [
      {
        section_id: "SEC1",
        heading: "Sources",
        content_markdown: "Claims [S1][S2][S3][S4].",
        source_ids: ["S1", "S2", "S3", "S4"],
        claim_ids: [],
        consensus_score: 0.9,
        contested: false,
      },
    ],
    sources,
    evidence_graph: { claims: [], edges: [], conflicts: [] },
    steps: [],
    overall_consensus: 0.9,
    metrics: {
      total_duration_ms: 1000,
      sources_retrieved: 4,
      cache_hits: 0,
      claims_extracted: 0,
      claims_quote_verified: 0,
      conflicts_detected: 0,
      llm_calls: 1,
      total_tokens: 100,
      providers_used: [],
    },
  };

  const listHtml = renderToStaticMarkup(
    React.createElement(SourceDrawer, {
      report,
      selectedSourceId: null,
      selectedClaimId: null,
      onSelect: () => {},
    })
  );
  assert.match(listHtml, /Published [^<]*1950/);
  assert.match(listHtml, /Updated [^<]*2025/);
  assert.match(listHtml, /Created [^<]*2024/);
  assert.doesNotMatch(listHtml, /2025-02-31/);
  assert.doesNotMatch(listHtml, /2025\/02\/31/);
  assert.doesNotMatch(listHtml, /Feb 31, 2025/);
  assert.doesNotMatch(listHtml, /Mar 3, 2025/);
  assert.doesNotMatch(listHtml, /Published [^<]*2025/);

  const detailHtml = renderToStaticMarkup(
    React.createElement(SourceDrawer, {
      report,
      selectedSourceId: "S2",
      selectedClaimId: null,
      onSelect: () => {},
    })
  );
  assert.match(detailHtml, /Updated [^<]*2025/);
  assert.doesNotMatch(detailHtml, /Published [^<]*2025/);

  const reportHtml = renderToStaticMarkup(
    React.createElement(ReportViewer, {
      report,
      selectedSourceId: null,
      onOpenSource: () => {},
      onReset: () => {},
    })
  );
  assert.match(reportHtml, /Published [^<]*1950/);
  assert.match(reportHtml, /Updated [^<]*2025/);
  assert.match(reportHtml, /Created [^<]*2024/);
  assert.doesNotMatch(reportHtml, /2025-02-31/);
  assert.doesNotMatch(reportHtml, /2025\/02\/31/);
  assert.doesNotMatch(reportHtml, /Feb 31, 2025/);
  assert.doesNotMatch(reportHtml, /Mar 3, 2025/);
  assert.doesNotMatch(reportHtml, /Published [^<]*2025/);
});
