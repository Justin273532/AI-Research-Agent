import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  applyProgressEvent,
  createInitialLiveProgress,
} from "../src/lib/live-progress.ts";
import { subscribeResearchStream } from "../src/lib/api.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");
const repoDir = path.resolve(webDir, "..");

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

test("applyProgressEvent tracks extract stage, typed cumulative counters, and atomic conflict snapshots", () => {
  let state = createInitialLiveProgress(1000);

  // Stage 2 search -> Stage 2 extract (reading pages) -> Stage 3 claims -> Stage 4 skeptic -> Stage 6 tie-breaker
  const sequence = [
    {
      run_id: "r1",
      event_type: "stage_start",
      stage: "search",
      message: "Searching sources...",
      timestamp: "2026-12-28T00:00:01Z",
      counters: { searches: 0, sources: 0, claims: 0, conflicts: 0 },
    },
    {
      run_id: "r1",
      event_type: "stage_start",
      stage: "extract",
      message: "Reading and cleaning source pages...",
      timestamp: "2026-12-28T00:00:02Z",
      counters: { searches: 2, sources: 0, claims: 0, conflicts: 0 },
    },
    {
      run_id: "r1",
      event_type: "step_logged",
      stage: "extract",
      message: "Fetch & clean unique sources: 999 clean sources",
      timestamp: "2026-12-28T00:00:03Z",
      // Deliberately misleading display strings to prove reducer NEVER regex-parses text
      step: {
        step_index: 3,
        timestamp: "2026-12-28T00:00:03Z",
        stage: "extract",
        action: "Fetch & clean unique sources",
        input_summary: "777 raw search hits",
        output_summary: "999 clean sources (0 from page cache)",
        provider: "",
        cache_hit: false,
        duration_ms: 120,
        metadata: {},
      },
      counters: { searches: 2, sources: 3, claims: 0, conflicts: 0 },
    },
    // Duplicate step_index replay must not double-count steps or counters
    {
      run_id: "r1",
      event_type: "step_logged",
      stage: "extract",
      message: "Fetch & clean unique sources: 999 clean sources",
      timestamp: "2026-12-28T00:00:03Z",
      step: {
        step_index: 3,
        timestamp: "2026-12-28T00:00:03Z",
        stage: "extract",
        action: "Fetch & clean unique sources",
        input_summary: "777 raw search hits",
        output_summary: "999 clean sources (0 from page cache)",
        provider: "",
        cache_hit: false,
        duration_ms: 120,
        metadata: {},
      },
      counters: { searches: 2, sources: 3, claims: 0, conflicts: 0 },
    },
    {
      run_id: "r1",
      event_type: "step_logged",
      stage: "skeptic",
      message: "Counter-evidence claims added",
      timestamp: "2026-12-28T00:00:04Z",
      step: {
        step_index: 4,
        timestamp: "2026-12-28T00:00:04Z",
        stage: "skeptic",
        action: "Extract counter-evidence claims",
        input_summary: "555 new skeptical sources",
        output_summary: "+888 claims extracted",
        provider: "groq:v1",
        cache_hit: false,
        duration_ms: 90,
        metadata: {},
      },
      counters: { searches: 4, sources: 5, claims: 9, conflicts: 0 },
    },
    {
      run_id: "r1",
      event_type: "conflicts_updated",
      stage: "graph",
      message: "2 source disagreement(s) tracked",
      timestamp: "2026-12-28T00:00:05Z",
      payload: {
        conflicts: [
          { conflict_id: "K1", topic: "Energy density", conflict_type: "unresolved_debate", resolved: false },
          { conflict_id: "K2", topic: "Stale timeline", conflict_type: "temporal_shift", resolved: false },
        ],
      },
      counters: { searches: 4, sources: 5, claims: 9, conflicts: 2 },
    },
  ];

  for (const ev of sequence) {
    state = applyProgressEvent(state, ev);
  }

  assert.equal(state.steps.length, 2);
  assert.ok(state.visitedStages.includes("extract"));
  assert.deepEqual(state.counters, { searches: 4, sources: 5, claims: 9, conflicts: 2 });
  assert.deepEqual(
    state.conflicts.map((c) => c.conflict_id),
    ["K1", "K2"]
  );

  // Revised snapshot removes stale K2 and updates K1 to resolved + adds tie-breaker sources/claims
  state = applyProgressEvent(state, {
    run_id: "r1",
    event_type: "conflicts_updated",
    stage: "graph",
    message: "1 source disagreement(s) tracked",
    timestamp: "2026-12-28T00:00:06Z",
    payload: {
      conflicts: [
        { conflict_id: "K1", topic: "Energy density", conflict_type: "unresolved_debate", resolved: true },
      ],
    },
    counters: { searches: 6, sources: 7, claims: 12, conflicts: 1 },
  });
  assert.deepEqual(
    state.conflicts.map((c) => [c.conflict_id, c.resolved]),
    [["K1", true]]
  );
  assert.deepEqual(state.counters, { searches: 6, sources: 7, claims: 12, conflicts: 1 });

  // Revised snapshot with ZERO conflicts clears all stale IDs cleanly
  state = applyProgressEvent(state, {
    run_id: "r1",
    event_type: "conflicts_updated",
    stage: "graph",
    message: "No unresolved source disagreements",
    timestamp: "2026-12-28T00:00:07Z",
    payload: { conflicts: [] },
    counters: { searches: 6, sources: 7, claims: 12, conflicts: 0 },
  });
  assert.deepEqual(state.conflicts, []);
  assert.equal(state.counters.conflicts, 0);
});

test("applyProgressEvent keeps conflict counter synchronized on legacy conflict_found and atomic [K1,K2]->[K3] transitions", () => {
  // 1. Legacy conflict_found events without typed counters still keep counters.conflicts in sync
  let legacy = createInitialLiveProgress(1000);
  legacy = applyProgressEvent(legacy, {
    run_id: "r_legacy",
    event_type: "conflict_found",
    stage: "graph",
    message: "Conflict: Density",
    timestamp: "2026-12-28T00:00:01Z",
    payload: { conflict_id: "K1", topic: "Density", conflict_type: "unresolved_debate", resolved: false },
  });
  assert.deepEqual(
    legacy.conflicts.map((c) => c.conflict_id),
    ["K1"]
  );
  assert.equal(legacy.counters.conflicts, 1);

  legacy = applyProgressEvent(legacy, {
    run_id: "r_legacy",
    event_type: "conflict_found",
    stage: "graph",
    message: "Conflict: Timeline",
    timestamp: "2026-12-28T00:00:02Z",
    payload: { conflict_id: "K2", topic: "Timeline", conflict_type: "temporal_shift", resolved: false },
  });
  assert.equal(legacy.conflicts.length, 2);
  assert.equal(legacy.counters.conflicts, 2);

  // 2. Atomic transition [K1, K2] -> [K3]: snapshot precedes conflict_found(K3) & step_logged so UI never sees 3 conflicts
  const transitionEvents = [
    {
      run_id: "r_legacy",
      event_type: "conflicts_updated",
      stage: "graph",
      message: "1 source disagreement(s) tracked",
      timestamp: "2026-12-28T00:00:03Z",
      payload: {
        conflicts: [
          { conflict_id: "K3", topic: "Consolidated", conflict_type: "unresolved_debate", resolved: true },
        ],
      },
      counters: { searches: 5, sources: 4, claims: 6, conflicts: 1 },
    },
    {
      run_id: "r_legacy",
      event_type: "conflict_found",
      stage: "graph",
      message: "Updated Conflict: Consolidated",
      timestamp: "2026-12-28T00:00:03Z",
      payload: { conflict_id: "K3", topic: "Consolidated", conflict_type: "unresolved_debate", resolved: true },
      counters: { searches: 5, sources: 4, claims: 6, conflicts: 1 },
    },
    {
      run_id: "r_legacy",
      event_type: "step_logged",
      stage: "graph",
      message: "Re-arbitrate Evidence Graph",
      timestamp: "2026-12-28T00:00:03Z",
      counters: { searches: 5, sources: 4, claims: 6, conflicts: 1 },
    },
  ];

  for (const ev of transitionEvents) {
    legacy = applyProgressEvent(legacy, ev);
    assert.deepEqual(
      legacy.conflicts.map((c) => c.conflict_id),
      ["K3"]
    );
    assert.equal(legacy.counters.conflicts, 1);
    assert.equal(legacy.conflicts.length, legacy.counters.conflicts);
  }
});

test("subscribeResearchStream subscribes to conflicts_updated SSE events", () => {
  const previous = globalThis.EventSource;
  let source;
  class FakeEventSource {
    static CLOSED = 2;
    listeners = new Map();
    constructor() {
      source = this;
      this.readyState = 1;
    }
    addEventListener(type, callback) {
      this.listeners.set(type, callback);
    }
    close() {
      this.readyState = FakeEventSource.CLOSED;
    }
    emit(eventType, payload) {
      this.listeners.get(eventType)?.({ data: JSON.stringify(payload) });
    }
  }
  globalThis.EventSource = FakeEventSource;
  try {
    const received = [];
    const cleanup = subscribeResearchStream("run_1", {
      onEvent: (ev) => received.push(ev),
      onComplete: () => {},
      onError: () => {},
      onCancelled: () => {},
      onLost: () => {},
    });
    assert.ok(source.listeners.has("conflicts_updated"));
    source.emit("conflicts_updated", {
      run_id: "run_1",
      event_type: "conflicts_updated",
      stage: "graph",
      message: "Cleared",
      timestamp: "2026-12-28T00:00:00Z",
      payload: { conflicts: [] },
      counters: { searches: 2, sources: 2, claims: 4, conflicts: 0 },
    });
    assert.equal(received.length, 1);
    assert.equal(received[0].event_type, "conflicts_updated");
    assert.deepEqual(received[0].payload.conflicts, []);
    cleanup();
  } finally {
    globalThis.EventSource = previous;
  }
});

test("RunProgress renders Reading pages as active stage and displays typed counters without regex parsing", async () => {
  const { RunProgress } = await loadBundledComponent("src/components/RunProgress.tsx");
  const extractHtml = renderToStaticMarkup(
    React.createElement(RunProgress, {
      topic: "Solid-state batteries",
      stage: "extract",
      visitedStages: ["planner", "search", "extract"],
      message: "Reading and cleaning source pages...",
      steps: [
        {
          step_index: 1,
          timestamp: "2026-12-28T00:00:00Z",
          stage: "search",
          action: "Search [duckduckgo]",
          input_summary: "q",
          output_summary: "999 clean sources and 888 claims extracted",
          provider: "duckduckgo",
          cache_hit: false,
          duration_ms: 10,
          metadata: {},
        },
      ],
      conflicts: [],
      counters: { searches: 3, sources: 5, claims: 7, conflicts: 0 },
      startedAt: Date.now() - 2000,
      phase: "running",
      error: null,
      reconnecting: false,
      onCancel: () => {},
      onRetry: () => {},
      onEdit: () => {},
    })
  );

  // Reading pages (`extract`) is the active current step
  assert.match(extractHtml, /aria-current="step"[^>]*>[\s\S]*?Reading pages/);
  // Typed counters render exact values, never 999 / 888 from display string
  assert.match(extractHtml, /Searches<\/dt><dd[^>]*>3<\/dd>/);
  assert.match(extractHtml, /Pages read<\/dt><dd[^>]*>5<\/dd>/);
  assert.match(extractHtml, /Points extracted<\/dt><dd[^>]*>7<\/dd>/);
  assert.match(extractHtml, /Disagreements<\/dt><dd[^>]*>0<\/dd>/);
  assert.doesNotMatch(extractHtml, />999<\/dd>/);
  assert.doesNotMatch(extractHtml, />888<\/dd>/);
  // Zero conflicts section is hidden when snapshot is empty
  assert.doesNotMatch(extractHtml, /Disagreements found so far/);
});

test("Packaged static bundle contains conflicts_updated SSE support", () => {
  const assetsDir = path.join(repoDir, "src", "evidentia", "api", "static", "assets");
  const jsFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".js"));
  assert.ok(jsFiles.length > 0);
  const combined = jsFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");
  assert.match(combined, /conflicts_updated/);
});
