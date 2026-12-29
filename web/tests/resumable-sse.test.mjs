import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { parseSseEventId, subscribeResearchStream } from "../src/lib/api.ts";
import {
  applyProgressEvent,
  connectResumableRunStream,
  createInitialLiveProgress,
  nextResumeCursor,
  parseEpochSecondsToMs,
} from "../src/lib/live-progress.ts";
import { loadCurrentReport, StreamGeneration } from "../src/lib/run-state.ts";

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

function makeFakeEventSourceClass() {
  const instances = [];
  class FakeEventSource {
    static CONNECTING = 0;
    static OPEN = 1;
    static CLOSED = 2;
    listeners = new Map();
    closed = false;
    constructor(url) {
      this.url = url;
      this.readyState = FakeEventSource.OPEN;
      instances.push(this);
    }
    addEventListener(type, callback) {
      this.listeners.set(type, callback);
    }
    close() {
      this.closed = true;
      this.readyState = FakeEventSource.CLOSED;
    }
    emit(eventType, payload, lastEventId) {
      this.listeners.get(eventType)?.({
        data: JSON.stringify(payload),
        lastEventId: lastEventId === undefined ? "" : String(lastEventId),
      });
    }
    triggerClosedError() {
      this.readyState = FakeEventSource.CLOSED;
      this.onerror?.();
    }
  }
  return { FakeEventSource, instances };
}

test("parseSseEventId, nextResumeCursor, and subscribeResearchStream enforce monotonic cursors", () => {
  assert.equal(parseSseEventId("0"), 0);
  assert.equal(parseSseEventId("42"), 42);
  assert.equal(parseSseEventId(" 7 "), 7);
  assert.equal(parseSseEventId("-1"), null);
  assert.equal(parseSseEventId("abc"), null);
  assert.equal(parseSseEventId("1.5"), null);
  assert.equal(parseSseEventId("9".repeat(25)), null);
  assert.equal(nextResumeCursor(null), 0);
  assert.equal(nextResumeCursor(0), 1);
  assert.equal(nextResumeCursor(5), 6);

  const previous = globalThis.EventSource;
  const { FakeEventSource, instances } = makeFakeEventSourceClass();
  globalThis.EventSource = FakeEventSource;
  try {
    const received = [];
    const cleanup = subscribeResearchStream(
      "run_mono1",
      {
        onEvent: (ev, eventId) => received.push([eventId, ev.stage]),
        onComplete: () => {},
        onError: () => {},
        onCancelled: () => {},
        onLost: () => {},
      },
      { fromIndex: 3 }
    );
    assert.equal(instances.length, 1);
    assert.equal(instances[0].url, "/api/research/run_mono1/stream?from=3");

    // Stale events <= 2 (fromIndex - 1) must be dropped; 3 advances cursor; duplicate 3 & reordered 2 dropped
    instances[0].emit("stage_start", { run_id: "run_mono1", event_type: "stage_start", stage: "planner", message: "old", timestamp: "2026-12-29T00:00:00Z" }, "1");
    instances[0].emit("stage_start", { run_id: "run_mono1", event_type: "stage_start", stage: "search", message: "old", timestamp: "2026-12-29T00:00:01Z" }, "2");
    instances[0].emit("stage_start", { run_id: "run_mono1", event_type: "stage_start", stage: "extract", message: "ok", timestamp: "2026-12-29T00:00:02Z" }, "3");
    instances[0].emit("stage_start", { run_id: "run_mono1", event_type: "stage_start", stage: "planner", message: "dup", timestamp: "2026-12-29T00:00:02Z" }, "3");
    instances[0].emit("stage_start", { run_id: "run_mono1", event_type: "stage_start", stage: "search", message: "reordered", timestamp: "2026-12-29T00:00:01Z" }, "2");
    instances[0].emit("stage_start", { run_id: "run_mono1", event_type: "stage_start", stage: "claims", message: "ok", timestamp: "2026-12-29T00:00:03Z" }, "4");

    assert.deepEqual(received, [
      [3, "extract"],
      [4, "claims"],
    ]);
    cleanup();
  } finally {
    globalThis.EventSource = previous;
  }
});

test("connectResumableRunStream resumes strictly from confirmed cursor and blocks stale/duplicate rewinding", async () => {
  const previous = globalThis.EventSource;
  const { FakeEventSource, instances } = makeFakeEventSourceClass();
  globalThis.EventSource = FakeEventSource;
  try {
    let state = { ...createInitialLiveProgress(null), phase: "running" };
    let completedCount = 0;
    let lostCount = 0;
    const streams = new StreamGeneration();
    const isCurrent = streams.begin();

    const cleanup = connectResumableRunStream({
      runId: "run_resume1",
      isCurrent,
      subscribe: subscribeResearchStream,
      fetchStatus: async () => ({
        run_id: "run_resume1",
        topic: "Topic",
        status: "running",
        error: null,
        event_count: 3,
        started_at: 1798427400.5,
      }),
      onEvent: (ev, eventId) => {
        state = applyProgressEvent(state, ev, eventId);
      },
      onStartedAt: (ms) => {
        if (state.startedAt === null) state = { ...state, startedAt: ms };
      },
      onComplete: () => {
        completedCount += 1;
      },
      onError: () => {},
      onCancelled: () => {},
      onLost: () => {
        lostCount += 1;
      },
      onConnectionChange: () => {},
    });

    assert.equal(instances.length, 1);
    assert.equal(instances[0].url, "/api/research/run_resume1/stream");

    // Connection 1 delivers events 0, 1, 2
    instances[0].emit(
      "stage_start",
      { run_id: "run_resume1", event_type: "stage_start", stage: "planner", message: "Plan", timestamp: "2026-12-29T00:00:00Z", counters: { searches: 0, sources: 0, claims: 0, conflicts: 0 } },
      "0"
    );
    instances[0].emit(
      "stage_start",
      { run_id: "run_resume1", event_type: "stage_start", stage: "search", message: "Search", timestamp: "2026-12-29T00:00:01Z", counters: { searches: 2, sources: 0, claims: 0, conflicts: 0 } },
      "1"
    );
    instances[0].emit(
      "stage_start",
      { run_id: "run_resume1", event_type: "stage_start", stage: "extract", message: "Read", timestamp: "2026-12-29T00:00:02Z", counters: { searches: 2, sources: 3, claims: 0, conflicts: 0 } },
      "2"
    );
    assert.equal(state.stage, "extract");
    assert.equal(state.lastEventId, 2);

    // Transient disconnect triggers manual reconnect strictly from ?from=3
    instances[0].triggerClosedError();
    await new Promise((r) => setTimeout(r, 0));

    assert.equal(instances.length, 2);
    assert.equal(instances[1].url, "/api/research/run_resume1/stream?from=3");
    assert.equal(state.startedAt, 1798427400500);

    // Even if a stale event arrives from Connection 1 or replayed on Connection 2, state must not rewind
    instances[0].emit(
      "stage_start",
      { run_id: "run_resume1", event_type: "stage_start", stage: "planner", message: "stale", timestamp: "2026-12-29T00:00:00Z", counters: { searches: 0, sources: 0, claims: 0, conflicts: 0 } },
      "0"
    );
    instances[1].emit(
      "stage_start",
      { run_id: "run_resume1", event_type: "stage_start", stage: "search", message: "dup", timestamp: "2026-12-29T00:00:01Z", counters: { searches: 1, sources: 0, claims: 0, conflicts: 0 } },
      "1"
    );
    assert.equal(state.stage, "extract");
    assert.deepEqual(state.counters, { searches: 2, sources: 3, claims: 0, conflicts: 0 });

    // New event 3 advances state, and event 4 settles cleanly
    instances[1].emit(
      "stage_start",
      { run_id: "run_resume1", event_type: "stage_start", stage: "claims", message: "Claims", timestamp: "2026-12-29T00:00:03Z", counters: { searches: 2, sources: 3, claims: 5, conflicts: 0 } },
      "3"
    );
    assert.equal(state.stage, "claims");
    assert.equal(state.lastEventId, 3);
    assert.equal(state.counters.claims, 5);

    instances[1].emit(
      "run_complete",
      { run_id: "run_resume1", event_type: "run_complete", stage: "complete", message: "Done", timestamp: "2026-12-29T00:00:04Z", counters: { searches: 2, sources: 3, claims: 5, conflicts: 0 } },
      "4"
    );
    assert.equal(completedCount, 1);
    assert.equal(lostCount, 0);

    // Post-settlement error or stale callback cannot reopen or re-settle
    instances[1].triggerClosedError();
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(instances.length, 2);
    assert.equal(completedCount, 1);
    assert.equal(lostCount, 0);
    cleanup();
  } finally {
    globalThis.EventSource = previous;
  }
});

test("terminal states stay immutable and stale stream generations cannot overwrite newer state", async () => {
  const previous = globalThis.EventSource;
  const { FakeEventSource, instances } = makeFakeEventSourceClass();
  globalThis.EventSource = FakeEventSource;
  try {
    // 1. Terminal phase in applyProgressEvent rejects any later event
    const cancelledState = {
      ...createInitialLiveProgress(1000),
      stage: "search",
      phase: "cancelled",
      lastEventId: 2,
    };
    const afterLate = applyProgressEvent(
      cancelledState,
      { run_id: "r1", event_type: "stage_start", stage: "claims", message: "Late", timestamp: "2026-12-29T00:00:05Z" },
      3
    );
    assert.equal(afterLate, cancelledState);
    assert.equal(afterLate.stage, "search");
    assert.equal(afterLate.phase, "cancelled");

    // 2. Disconnect when server reports cancelled settles once and ignores subsequent events
    let cancelledCalls = 0;
    let errorCalls = 0;
    let resolveStatus;
    const streams = new StreamGeneration();
    const isCurrent = streams.begin();

    const cleanup = connectResumableRunStream({
      runId: "run_term1",
      isCurrent,
      subscribe: subscribeResearchStream,
      fetchStatus: () =>
        new Promise((resolve) => {
          resolveStatus = resolve;
        }),
      onEvent: () => {},
      onComplete: () => {},
      onError: () => {
        errorCalls += 1;
      },
      onCancelled: () => {
        cancelledCalls += 1;
      },
      onLost: () => {},
      onConnectionChange: () => {},
    });

    instances[0].triggerClosedError();
    resolveStatus({
      run_id: "run_term1",
      status: "cancelled",
      error: null,
      event_count: 1,
      started_at: 1798427400,
    });
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(cancelledCalls, 1);
    assert.equal(errorCalls, 0);
    // Repeated close/error cannot override terminal cancelled
    instances[0].triggerClosedError();
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(cancelledCalls, 1);
    cleanup();

    // 3. Stale generation invalidation while fetchStatus is in flight prevents zombie reconnect
    let zombieReconnected = false;
    let resolveStaleStatus;
    const gen2 = new StreamGeneration();
    const firstGen = gen2.begin();
    const cleanup2 = connectResumableRunStream({
      runId: "run_stale_gen",
      isCurrent: firstGen,
      subscribe: (...args) => {
        if (instances.length >= 2) zombieReconnected = true;
        return subscribeResearchStream(...args);
      },
      fetchStatus: () =>
        new Promise((resolve) => {
          resolveStaleStatus = resolve;
        }),
      onEvent: () => {},
      onComplete: () => {},
      onError: () => {},
      onCancelled: () => {},
      onLost: () => {},
      onConnectionChange: () => {},
    });
    instances[instances.length - 1].triggerClosedError();
    // Newer stream begins -> invalidates firstGen before fetchStatus resolves
    gen2.begin();
    resolveStaleStatus({
      run_id: "run_stale_gen",
      status: "running",
      error: null,
      event_count: 1,
      started_at: 1798427400,
    });
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(zombieReconnected, false);
    cleanup2();
  } finally {
    globalThis.EventSource = previous;
  }
});

test("parseEpochSecondsToMs converts Unix epoch seconds accurately and RunProgress renders reload timer", async () => {
  assert.equal(parseEpochSecondsToMs(1798427400.5), 1798427400500);
  assert.equal(parseEpochSecondsToMs(1798427400), 1798427400000);
  assert.equal(parseEpochSecondsToMs(null), null);
  assert.equal(parseEpochSecondsToMs(undefined), null);
  assert.equal(parseEpochSecondsToMs(0), null);
  assert.equal(parseEpochSecondsToMs(-50), null);
  assert.equal(parseEpochSecondsToMs(Number.NaN), null);
  assert.equal(parseEpochSecondsToMs(Number.POSITIVE_INFINITY), null);
  assert.equal(parseEpochSecondsToMs("1798427400"), null);

  const { RunProgress } = await loadBundledComponent("src/components/RunProgress.tsx");
  const serverStartedAtSeconds = Date.now() / 1000 - 95;
  const restoredStartedAtMs = parseEpochSecondsToMs(serverStartedAtSeconds);
  const html = renderToStaticMarkup(
    React.createElement(RunProgress, {
      topic: "Reload timer check",
      stage: "search",
      visitedStages: ["planner", "search"],
      message: "Searching...",
      steps: [],
      conflicts: [],
      counters: { searches: 1, sources: 0, claims: 0, conflicts: 0 },
      startedAt: restoredStartedAtMs,
      phase: "running",
      error: null,
      reconnecting: false,
      onCancel: () => {},
      onRetry: () => {},
      onEdit: () => {},
    })
  );
  // 95 seconds elapsed renders as 1m 35s (or 1m 36s across a second boundary), never years or negative
  assert.match(html, /1m 3[456]s/);

  // Future-skewed server timestamp clamps cleanly to 0s (never negative)
  const futureHtml = renderToStaticMarkup(
    React.createElement(RunProgress, {
      topic: "Skew clamp check",
      stage: "planner",
      visitedStages: ["planner"],
      message: "Starting...",
      steps: [],
      conflicts: [],
      counters: { searches: 0, sources: 0, claims: 0, conflicts: 0 },
      startedAt: Date.now() + 5000,
      phase: "running",
      error: null,
      reconnecting: false,
      onCancel: () => {},
      onRetry: () => {},
      onEdit: () => {},
    })
  );
  assert.match(futureHtml, />0s</);
});

test("viewing demo report keeps active research stream connected without overwriting demo on completion", async () => {
  const previous = globalThis.EventSource;
  const { FakeEventSource, instances } = makeFakeEventSourceClass();
  globalThis.EventSource = FakeEventSource;
  try {
    let route = "run_live";
    let displayedReport = null;
    let liveState = { ...createInitialLiveProgress(Date.now()), phase: "running" };
    let liveCleared = false;
    const streams = new StreamGeneration();
    const isCurrent = streams.begin();

    const cleanup = connectResumableRunStream({
      runId: "run_live",
      isCurrent,
      subscribe: subscribeResearchStream,
      fetchStatus: async () => ({ run_id: "run_live", status: "running", error: null, event_count: 1 }),
      onEvent: (ev, id) => {
        liveState = applyProgressEvent(liveState, ev, id);
      },
      onComplete: async () => {
        if (route === "run_live") {
          await loadCurrentReport("run_live", async () => ({ run_id: "run_live" }), () => isCurrent() && route === "run_live", (r) => {
            displayedReport = r;
          });
        }
        liveCleared = true;
      },
      onError: () => {},
      onCancelled: () => {},
      onLost: () => {},
      onConnectionChange: () => {},
    });

    // User opens demo report while run_live is active (streamGeneration is NOT invalidated)
    route = "demo_solid_state";
    await loadCurrentReport("demo_solid_state", async () => ({ run_id: "demo_solid_state" }), () => route === "demo_solid_state", (r) => {
      displayedReport = r;
    });
    assert.equal(displayedReport.run_id, "demo_solid_state");
    assert.equal(instances[0].closed, false);

    // Live stream continues receiving events while viewing demo
    instances[0].emit(
      "stage_start",
      { run_id: "run_live", event_type: "stage_start", stage: "extract", message: "Reading", timestamp: "2026-12-29T00:00:02Z", counters: { searches: 2, sources: 4, claims: 0, conflicts: 0 } },
      "1"
    );
    assert.equal(liveState.stage, "extract");
    assert.equal(liveState.counters.sources, 4);

    // Background completion clears live tracking without overwriting displayed demo report
    instances[0].emit(
      "run_complete",
      { run_id: "run_live", event_type: "run_complete", stage: "complete", message: "Done", timestamp: "2026-12-29T00:00:05Z" },
      "2"
    );
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(liveCleared, true);
    assert.equal(displayedReport.run_id, "demo_solid_state");
    cleanup();
  } finally {
    globalThis.EventSource = previous;
  }
});

test("packaged static bundle contains resumable ?from= cursor and started_at conversion logic", () => {
  const assetsDir = path.join(repoDir, "src", "evidentia", "api", "static", "assets");
  const jsFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".js"));
  assert.ok(jsFiles.length > 0);
  const combined = jsFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");
  assert.match(combined, /\?from=/);
  assert.match(combined, /lastEventId/);
});
