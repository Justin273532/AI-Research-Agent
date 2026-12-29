import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { parseSseEventId, parseValidProgressEvent, subscribeResearchStream } from "../src/lib/api.ts";
import {
  applyProgressEvent,
  computeReconnectDelayMs,
  connectResumableRunStream,
  createInitialLiveProgress,
  getRetryActionForPhase,
  isTerminalLivePhase,
  MAX_RECONNECT_DELAY_MS,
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
  assert.match(combined, /Load saved report/);
});

test("transient fetchStatus failure retries the same run with bounded backoff instead of entering lost immediately", async () => {
  assert.equal(computeReconnectDelayMs(1, 750), 750);
  assert.equal(computeReconnectDelayMs(2, 750), 1500);
  assert.equal(computeReconnectDelayMs(3, 750), 3000);
  assert.equal(computeReconnectDelayMs(4, 750), MAX_RECONNECT_DELAY_MS);
  assert.equal(computeReconnectDelayMs(10, 750), MAX_RECONNECT_DELAY_MS);

  const previous = globalThis.EventSource;
  const { FakeEventSource, instances } = makeFakeEventSourceClass();
  globalThis.EventSource = FakeEventSource;
  try {
    // 1. Single transient fetchStatus failure -> backs off, retries, and resumes the SAME run at ?from=2
    const sleeps = [];
    let statusAttempts = 0;
    let lostCount = 0;
    let reconnectingSignals = [];
    const received = [];
    const streams = new StreamGeneration();

    const cleanup = connectResumableRunStream({
      runId: "run_backoff1",
      isCurrent: streams.begin(),
      subscribe: subscribeResearchStream,
      maxManualReconnects: 3,
      reconnectBaseDelayMs: 750,
      sleep: async (ms) => {
        sleeps.push(ms);
      },
      fetchStatus: async () => {
        statusAttempts += 1;
        if (statusAttempts === 1) {
          throw new Error("Temporary 503 upstream glitch");
        }
        return {
          run_id: "run_backoff1",
          topic: "Topic",
          status: "running",
          error: null,
          event_count: 2,
          started_at: 1798427400,
        };
      },
      onEvent: (ev, id) => received.push([id, ev.stage]),
      onComplete: () => {},
      onError: () => {},
      onCancelled: () => {},
      onLost: () => {
        lostCount += 1;
      },
      onConnectionChange: (flag) => reconnectingSignals.push(flag),
    });

    instances[0].emit(
      "stage_start",
      { run_id: "run_backoff1", event_type: "stage_start", stage: "planner", message: "Plan", timestamp: "2026-12-29T00:00:00Z" },
      "0"
    );
    instances[0].emit(
      "stage_start",
      { run_id: "run_backoff1", event_type: "stage_start", stage: "search", message: "Search", timestamp: "2026-12-29T00:00:01Z" },
      "1"
    );

    instances[0].triggerClosedError();
    await new Promise((r) => setTimeout(r, 0));

    assert.equal(statusAttempts, 2);
    assert.deepEqual(sleeps, [750]);
    assert.equal(lostCount, 0);
    assert.equal(instances.length, 2);
    assert.equal(instances[1].url, "/api/research/run_backoff1/stream?from=2");
    assert.ok(reconnectingSignals.includes(true));

    // Receiving a new event on the recovered stream advances cursor and resets retry budget
    instances[1].emit(
      "stage_start",
      { run_id: "run_backoff1", event_type: "stage_start", stage: "extract", message: "Read", timestamp: "2026-12-29T00:00:02Z" },
      "2"
    );
    assert.deepEqual(received, [
      [0, "planner"],
      [1, "search"],
      [2, "extract"],
    ]);
    cleanup();

    // 2. Persistent fetchStatus outage exhausts bounded manual retries with exponential backoff, then enters lost
    const outageSleeps = [];
    let outageAttempts = 0;
    let outageLost = 0;
    const outageStart = instances.length;
    const cleanup2 = connectResumableRunStream({
      runId: "run_outage1",
      isCurrent: streams.begin(),
      subscribe: subscribeResearchStream,
      maxManualReconnects: 3,
      reconnectBaseDelayMs: 750,
      sleep: async (ms) => {
        outageSleeps.push(ms);
      },
      fetchStatus: async () => {
        outageAttempts += 1;
        throw new Error("Server temporarily unreachable");
      },
      onEvent: () => {},
      onComplete: () => {},
      onError: () => {},
      onCancelled: () => {},
      onLost: () => {
        outageLost += 1;
      },
      onConnectionChange: () => {},
    });

    instances[outageStart].triggerClosedError();
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(outageAttempts, 4); // initial check + 3 manual retries
    assert.deepEqual(outageSleeps, [750, 1500, 3000]);
    assert.equal(outageLost, 1);
    cleanup2();

    // 3. Terminal HTTP 404 transitions to lost immediately without wasting retry sleeps
    const notFoundSleeps = [];
    let notFoundAttempts = 0;
    let notFoundLost = 0;
    const nfStart = instances.length;
    const cleanup3 = connectResumableRunStream({
      runId: "run_404",
      isCurrent: streams.begin(),
      subscribe: subscribeResearchStream,
      maxManualReconnects: 3,
      sleep: async (ms) => {
        notFoundSleeps.push(ms);
      },
      fetchStatus: async () => {
        notFoundAttempts += 1;
        const err = new Error("Not found");
        err.status = 404;
        throw err;
      },
      onEvent: () => {},
      onComplete: () => {},
      onError: () => {},
      onCancelled: () => {},
      onLost: () => {
        notFoundLost += 1;
      },
      onConnectionChange: () => {},
    });

    instances[nfStart].triggerClosedError();
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(notFoundAttempts, 1);
    assert.deepEqual(notFoundSleeps, []);
    assert.equal(notFoundLost, 1);
    cleanup3();
  } finally {
    globalThis.EventSource = previous;
  }
});

test("completed research stays completed on transient report fetch error and retries report load only", async () => {
  assert.equal(isTerminalLivePhase("completed"), true);
  assert.equal(getRetryActionForPhase("completed"), "reload_report");
  assert.equal(getRetryActionForPhase("failed"), "restart_research");
  assert.equal(getRetryActionForPhase("lost"), "restart_research");

  // Late progress events must never mutate a completed run
  const completedState = {
    ...createInitialLiveProgress(1000),
    stage: "synthesize",
    visitedStages: ["planner", "search", "extract", "claims", "graph", "synthesize"],
    phase: "completed",
    lastEventId: 8,
  };
  const afterLate = applyProgressEvent(
    completedState,
    { run_id: "run_done1", event_type: "stage_start", stage: "search", message: "Late", timestamp: "2026-12-29T00:00:10Z" },
    9
  );
  assert.equal(afterLate, completedState);

  // Simulate onComplete -> transient getRun failure -> completed phase -> retry reloads report ONLY (0 new research runs)
  const previous = globalThis.EventSource;
  const { FakeEventSource, instances } = makeFakeEventSourceClass();
  globalThis.EventSource = FakeEventSource;
  try {
    let live = {
      runId: "run_done1",
      ...createInitialLiveProgress(Date.now()),
      phase: "running",
      error: null,
      reconnecting: false,
    };
    let loadedReport = null;
    let getRunCalls = 0;
    let startResearchCalls = 0;
    const streams = new StreamGeneration();
    const isCurrent = streams.begin();

    const fetchSavedReport = async (id) => {
      getRunCalls += 1;
      if (getRunCalls === 1) {
        throw new Error("Temporary 503 while loading saved report");
      }
      return { run_id: id, topic: "Saved topic" };
    };

    const cleanup = connectResumableRunStream({
      runId: "run_done1",
      isCurrent,
      subscribe: subscribeResearchStream,
      fetchStatus: async () => ({ run_id: "run_done1", status: "completed", error: null, event_count: 1 }),
      onEvent: (ev, id) => {
        if (live) live = applyProgressEvent(live, ev, id);
      },
      onComplete: async () => {
        try {
          await loadCurrentReport("run_done1", fetchSavedReport, isCurrent, (full) => {
            loadedReport = full;
          });
          live = null;
        } catch (err) {
          live = {
            ...live,
            phase: "completed",
            error: err instanceof Error ? err.message : "Could not load the finished report.",
            reconnecting: false,
          };
        }
      },
      onError: () => {},
      onCancelled: () => {},
      onLost: () => {},
      onConnectionChange: () => {},
    });

    instances[0].emit(
      "run_complete",
      { run_id: "run_done1", event_type: "run_complete", stage: "complete", message: "Done", timestamp: "2026-12-29T00:00:05Z" },
      "1"
    );
    await new Promise((r) => setTimeout(r, 0));

    assert.equal(getRunCalls, 1);
    assert.equal(loadedReport, null);
    assert.equal(live.phase, "completed");
    assert.match(live.error, /503/);

    // User clicks primary retry button -> dispatches reload_report, NEVER startResearch
    if (getRetryActionForPhase(live.phase) === "reload_report") {
      await loadCurrentReport("run_done1", fetchSavedReport, () => true, (full) => {
        loadedReport = full;
      });
      live = null;
    } else {
      startResearchCalls += 1;
    }
    assert.equal(startResearchCalls, 0);
    assert.equal(getRunCalls, 2);
    assert.equal(live, null);
    assert.deepEqual(loadedReport, { run_id: "run_done1", topic: "Saved topic" });
    cleanup();
  } finally {
    globalThis.EventSource = previous;
  }

  // UI renders Finished badge and Load saved report button (never Research failed or Try again)
  const { RunProgress } = await loadBundledComponent("src/components/RunProgress.tsx");
  const html = renderToStaticMarkup(
    React.createElement(RunProgress, {
      topic: "Completed report reload check",
      stage: "synthesize",
      visitedStages: ["planner", "search", "extract", "claims", "graph", "synthesize"],
      message: "Done",
      steps: [],
      conflicts: [],
      counters: { searches: 3, sources: 5, claims: 9, conflicts: 1 },
      startedAt: Date.now() - 45_000,
      phase: "completed",
      error: "Request failed (HTTP 503)",
      reconnecting: false,
      onCancel: () => {},
      onRetry: () => {},
      onEdit: () => {},
    })
  );
  assert.match(html, />Finished</);
  assert.match(html, /Load saved report/);
  assert.match(html, /will not run new searches or AI calls/);
  assert.doesNotMatch(html, /Research failed/);
});

test("SSE parser validates payload structure and run_id before accepting events or advancing cursor", () => {
  assert.equal(parseValidProgressEvent(null, "run_val1", { hasCursor: true }), null);
  assert.equal(parseValidProgressEvent({}, "run_val1", { hasCursor: true }), null);
  assert.equal(parseValidProgressEvent([], "run_val1", { hasCursor: true }), null);
  assert.equal(
    parseValidProgressEvent({ event_type: "stage_start", stage: "search", message: "missing run_id" }, "run_val1", {
      hasCursor: true,
    }),
    null
  );
  assert.equal(
    parseValidProgressEvent(
      { run_id: "other_run", event_type: "stage_start", stage: "search", message: "wrong run" },
      "run_val1",
      { hasCursor: true }
    ),
    null
  );

  const previous = globalThis.EventSource;
  const { FakeEventSource, instances } = makeFakeEventSourceClass();
  globalThis.EventSource = FakeEventSource;
  try {
    const received = [];
    let completed = 0;
    const cleanup = subscribeResearchStream("run_val1", {
      onEvent: (ev, id) => received.push([id, ev.stage, ev.message]),
      onComplete: () => {
        completed += 1;
      },
      onError: () => {},
      onCancelled: () => {},
      onLost: () => {},
    });

    // Malformed payloads at id=3 must NOT throw, must NOT fire onEvent, and must NOT advance cursor
    assert.doesNotThrow(() => {
      instances[0].emit("stage_start", null, "3");
      instances[0].emit("stage_start", {}, "3");
      instances[0].emit("stage_start", [], "3");
      instances[0].emit("stage_start", { event_type: "stage_start", stage: "search", message: "no run id" }, "3");
      instances[0].emit(
        "stage_start",
        { run_id: "other_run", event_type: "stage_start", stage: "search", message: "wrong run" },
        "3"
      );
      instances[0].emit(
        "stage_start",
        { run_id: "run_val1", event_type: "step_logged", stage: "search", message: "event_type mismatch" },
        "3"
      );
    });
    assert.deepEqual(received, []);

    // Valid event at the SAME cursor id=3 must STILL be accepted (cursor was not poisoned!)
    instances[0].emit(
      "stage_start",
      { run_id: "run_val1", event_type: "stage_start", stage: "extract", message: "Valid frame", timestamp: "2026-12-29T00:00:02Z" },
      "3"
    );
    assert.deepEqual(received, [[3, "extract", "Valid frame"]]);

    // End event with mismatched run_id is ignored; end event with null data does not throw
    assert.doesNotThrow(() => {
      instances[0].emit("end", { run_id: "other_run", status: "completed" });
    });
    assert.equal(completed, 0);
    assert.doesNotThrow(() => {
      instances[0].emit("end", null);
    });
    assert.equal(completed, 1);

    cleanup();
  } finally {
    globalThis.EventSource = previous;
  }
});
