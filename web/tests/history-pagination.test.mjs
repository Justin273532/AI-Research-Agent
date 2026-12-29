import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  applyHistoryPageError,
  applyHistoryPageResponse,
  beginHistoryQuery,
  beginNextHistoryPage,
  beginPrevHistoryPage,
  createInitialHistoryState,
  formatHistorySummary,
  planReloadAfterDelete,
} from "../src/lib/history.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");
const repoDir = path.resolve(webDir, "..");

function makeSummary(id, topic = `Topic ${id}`) {
  return {
    run_id: id,
    topic,
    depth: "standard",
    created_at: "2026-12-29T00:00:00Z",
    overall_consensus: 0.85,
    sources_count: 4,
    conflicts_count: 1,
  };
}

async function loadBundledHistoryView() {
  const scratchRoot = path.join(webDir, ".vite");
  fs.mkdirSync(scratchRoot, { recursive: true });
  const tmpDir = fs.mkdtempSync(path.join(scratchRoot, "ssr-history-"));
  const outFile = path.join(tmpDir, "bundle.mjs");
  try {
    await esbuild.build({
      entryPoints: [path.join(webDir, "src/components/HistoryView.tsx")],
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

test("history pagination state machine navigates pages, resets cleanly on query change, and deduplicates", () => {
  let state = createInitialHistoryState();
  assert.equal(state.loading, true);
  assert.equal(state.pageIndex, 0);

  // Page 1 response (with a defensive duplicate check)
  state = applyHistoryPageResponse(state, {
    items: [makeSummary("run_10"), makeSummary("run_09"), makeSummary("run_09")],
    next_cursor: "cur_p2",
    has_more: true,
    total_count: 250,
    matching_count: 250,
    limit: 2,
    query: "",
  });
  assert.deepEqual(
    state.items.map((i) => i.run_id),
    ["run_10", "run_09"]
  );
  assert.equal(state.hasMore, true);
  assert.equal(formatHistorySummary(state), "Showing 2 of 250 · Page 1");

  // Advance to page 2
  const nextPlan = beginNextHistoryPage(state);
  assert.ok(nextPlan);
  assert.equal(nextPlan.cursor, "cur_p2");
  assert.equal(nextPlan.state.pageIndex, 1);
  assert.deepEqual(nextPlan.state.cursorStack, [null, "cur_p2"]);

  state = applyHistoryPageResponse(nextPlan.state, {
    items: [makeSummary("run_08"), makeSummary("run_07")],
    next_cursor: "cur_p3",
    has_more: true,
    total_count: 250,
    matching_count: 250,
    limit: 2,
    query: "",
  });
  assert.equal(formatHistorySummary(state), "Showing 2 of 250 · Page 2");

  // Deletion of earlier-page items (e.g. 52 reports -> 3 deleted on earlier pages -> page 3 with 2 of 49)
  // must NEVER claim an inverted range ("Showing 51–49 of 49") or impossible "Page 3 of 2".
  const page3AfterEarlierDeletes = {
    pageIndex: 2,
    items: [makeSummary("run_02"), makeSummary("run_01")],
    matchingCount: 49,
    hasMore: false,
  };
  const summary = formatHistorySummary(page3AfterEarlierDeletes);
  assert.equal(summary, "Showing 2 of 49 · Page 3");
  assert.doesNotMatch(summary, /51–49|Page 3 of 2/);

  // Navigate back to page 1 uses saved null cursor
  const prevPlan = beginPrevHistoryPage(state);
  assert.ok(prevPlan);
  assert.equal(prevPlan.cursor, null);
  assert.equal(prevPlan.state.pageIndex, 0);

  // Changing search query always resets cursorStack and pageIndex to 0
  const searchPlan = beginHistoryQuery(state, "  solid-state  ");
  assert.equal(searchPlan.query, "solid-state");
  assert.equal(searchPlan.cursor, null);
  assert.equal(searchPlan.state.pageIndex, 0);
  assert.deepEqual(searchPlan.state.cursorStack, [null]);
  assert.equal(searchPlan.state.hasMore, false);

  // Error transition keeps state recoverable
  const errored = applyHistoryPageError(searchPlan.state, "Request failed (HTTP 503)");
  assert.equal(errored.loading, false);
  assert.equal(errored.error, "Request failed (HTTP 503)");
});

test("planReloadAfterDelete steps back when deleting the last item on page > 0 and reloads current page otherwise", () => {
  // On page 2 (index 1) with a single remaining item -> deleting it steps back to page 1 (cursor null)
  const page2Single = applyHistoryPageResponse(
    {
      ...createInitialHistoryState(),
      cursorStack: [null, "cur_p2"],
      pageIndex: 1,
      appliedQuery: "battery",
    },
    {
      items: [makeSummary("run_last")],
      next_cursor: null,
      has_more: false,
      total_count: 40,
      matching_count: 3,
      limit: 2,
      query: "battery",
    }
  );
  const stepBackPlan = planReloadAfterDelete(page2Single, "run_last");
  assert.equal(stepBackPlan.state.pageIndex, 0);
  assert.equal(stepBackPlan.cursor, null);
  assert.equal(stepBackPlan.query, "battery");
  assert.deepEqual(stepBackPlan.state.cursorStack, [null]);

  // On page 2 with multiple items -> deleting one reloads page 2 from cur_p2 to backfill the slot
  const page2Multi = applyHistoryPageResponse(
    {
      ...createInitialHistoryState(),
      cursorStack: [null, "cur_p2"],
      pageIndex: 1,
      appliedQuery: "",
    },
    {
      items: [makeSummary("run_08"), makeSummary("run_07")],
      next_cursor: "cur_p3",
      has_more: true,
      total_count: 10,
      matching_count: 10,
      limit: 2,
      query: "",
    }
  );
  const stayPlan = planReloadAfterDelete(page2Multi, "run_08");
  assert.equal(stayPlan.state.pageIndex, 1);
  assert.equal(stayPlan.cursor, "cur_p2");
  assert.deepEqual(
    stayPlan.state.items.map((i) => i.run_id),
    ["run_07"]
  );
});

test("HistoryView renders loading state safely in SSR and packaged bundle uses /api/history pagination", async () => {
  const { HistoryView } = await loadBundledHistoryView();
  const html = renderToStaticMarkup(
    React.createElement(HistoryView, {
      fetchHistory: async () => ({
        items: [],
        next_cursor: null,
        has_more: false,
        total_count: 0,
        matching_count: 0,
        limit: 25,
        query: "",
      }),
      onDelete: async () => {},
      onLoadDemo: () => {},
    })
  );
  assert.match(html, /History/);
  assert.match(html, /Loading saved reports/);

  const assetsDir = path.join(repoDir, "src", "evidentia", "api", "static", "assets");
  const jsFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".js"));
  assert.ok(jsFiles.length > 0);
  const bundle = jsFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");
  assert.match(bundle, /\/api\/history/);
  assert.match(bundle, /History pagination/);
  assert.match(bundle, /Search all saved reports/);
});
