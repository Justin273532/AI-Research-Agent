import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  DEFAULT_EVAL_LIMIT,
  getEvalLimitOptions,
  getSelectableEvalMax,
  MAX_EVAL_LIMIT,
  parseManualEvalLimit,
  resolveEvalLimit,
} from "../src/lib/eval-selection.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");
const repoDir = path.resolve(webDir, "..");

function makeBenchmarks(count) {
  return Array.from({ length: count }, (_, idx) => ({
    case_id: `case_${idx + 1}`,
    question: `Benchmark question #${idx + 1}?`,
    category: "general",
    expected_facts: [`Fact ${idx + 1}`],
    forbidden_myths: [],
    expect_contradiction: idx % 2 === 1,
    expected_conflict_topic: null,
  }));
}

async function loadBundledEvalDashboard() {
  const scratchRoot = path.join(webDir, ".vite");
  fs.mkdirSync(scratchRoot, { recursive: true });
  const tmpDir = fs.mkdtempSync(path.join(scratchRoot, "ssr-eval-"));
  const outFile = path.join(tmpDir, "bundle.mjs");
  try {
    await esbuild.build({
      entryPoints: [path.join(webDir, "src/components/EvalDashboard.tsx")],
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

test("resolveEvalLimit initializes default after async benchmark load and preserves manual user choice", () => {
  assert.equal(DEFAULT_EVAL_LIMIT, 2);
  assert.equal(MAX_EVAL_LIMIT, 10);

  // Loading / empty -> null (no invalid selection fabricated)
  assert.equal(resolveEvalLimit(0, null), null);
  assert.equal(resolveEvalLimit(-1, null), null);
  assert.deepEqual(getEvalLimitOptions(0), []);

  // Async arrival of 6 benchmarks with no manual choice -> defaults to 2 (NOT stuck at 1)
  assert.equal(resolveEvalLimit(6, null), 2);
  assert.deepEqual(getEvalLimitOptions(6), [1, 2, 3, 4, 5, 6]);

  // Async arrival of only 1 benchmark -> defaults to 1
  assert.equal(resolveEvalLimit(1, null), 1);
  assert.deepEqual(getEvalLimitOptions(1), [1]);

  // More than backend max (10) -> capped at 10 selectable options, default remains 2
  assert.equal(getSelectableEvalMax(15), 10);
  assert.equal(resolveEvalLimit(15, null), 2);
  assert.equal(getEvalLimitOptions(15).length, 10);

  // Manual user choice (e.g. 1 or 4) is NOT overwritten on refresh or benchmark list growth
  assert.equal(resolveEvalLimit(6, 1), 1);
  assert.equal(resolveEvalLimit(8, 1), 1);
  assert.equal(resolveEvalLimit(6, 4), 4);
  assert.equal(resolveEvalLimit(9, 4), 4);

  // Manual choice exceeding a shrunken benchmark count clamps cleanly into valid range
  assert.equal(resolveEvalLimit(3, 5), 3);
  assert.equal(resolveEvalLimit(0, 4), null);

  // Manual input parsing rejects invalid values
  assert.equal(parseManualEvalLimit("3", 6), 3);
  assert.equal(parseManualEvalLimit("", 6), null);
  assert.equal(parseManualEvalLimit("0", 6), null);
  assert.equal(parseManualEvalLimit("7", 6), null);
  assert.equal(parseManualEvalLimit("abc", 6), null);
  assert.equal(parseManualEvalLimit("1", 0), null);
});

test("EvalDashboard renders loading, empty, single, and multi-benchmark states without auto-running evals", async () => {
  const { EvalDashboard } = await loadBundledEvalDashboard();
  let runEvalCalls = 0;
  const onRunEval = () => {
    runEvalCalls += 1;
  };

  // 1. Loading state (benchmarks not yet arrived): disabled placeholder, no invalid "1 question" option
  const loadingHtml = renderToStaticMarkup(
    React.createElement(EvalDashboard, {
      benchmarks: [],
      benchmarksLoading: true,
      evalRuns: [],
      running: false,
      canRun: true,
      onRunEval,
    })
  );
  assert.match(loadingHtml, /Loading questions…/);
  assert.doesNotMatch(loadingHtml, /1 question/);
  assert.match(loadingHtml, /<select[^>]*disabled=""/);
  assert.match(loadingHtml, /<button[^>]*disabled=""[^>]*>.*Run checks/);

  // 2. Loaded empty suite: explicit "No test questions" disabled placeholder
  const emptyHtml = renderToStaticMarkup(
    React.createElement(EvalDashboard, {
      benchmarks: [],
      benchmarksLoading: false,
      evalRuns: [],
      running: false,
      canRun: true,
      onRunEval,
    })
  );
  assert.match(emptyHtml, /No test questions/);
  assert.doesNotMatch(emptyHtml, /1 question/);
  assert.match(emptyHtml, /<select[^>]*disabled=""/);

  // 3. Single benchmark available: selects 1 question
  const oneHtml = renderToStaticMarkup(
    React.createElement(EvalDashboard, {
      benchmarks: makeBenchmarks(1),
      benchmarksLoading: false,
      evalRuns: [],
      running: false,
      canRun: true,
      onRunEval,
    })
  );
  assert.match(oneHtml, /<option value="1" selected="">1 question<\/option>/);
  assert.doesNotMatch(oneHtml, /<select[^>]*disabled/);

  // 4. Five benchmarks available: selects 2 questions by default and labels all 5
  const manyHtml = renderToStaticMarkup(
    React.createElement(EvalDashboard, {
      benchmarks: makeBenchmarks(5),
      benchmarksLoading: false,
      evalRuns: [],
      running: false,
      canRun: true,
      onRunEval,
    })
  );
  assert.match(manyHtml, /<option value="2" selected="">2 questions<\/option>/);
  assert.match(manyHtml, /<option value="5">All 5 questions<\/option>/);

  // Rendering never schedules automatic eval work
  assert.equal(runEvalCalls, 0);
});

test("packaged static bundle contains deferred Quality Checks selection states", () => {
  const assetsDir = path.join(repoDir, "src", "evidentia", "api", "static", "assets");
  const jsFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".js"));
  assert.ok(jsFiles.length > 0);
  const bundle = jsFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");
  assert.match(bundle, /Loading questions…/);
  assert.match(bundle, /No test questions/);
});
