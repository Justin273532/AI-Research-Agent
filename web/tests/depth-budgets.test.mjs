import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { DEFAULT_DEPTH_BUDGETS, DEPTH_OPTIONS, getDepthOptions, resolveDepthBudgetStatus } from "../src/lib/labels.ts";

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

test("getDepthOptions aligns default and configured API depth budgets", () => {
  assert.deepEqual(DEFAULT_DEPTH_BUDGETS, { quick: 5, standard: 10, deep: 14 });
  assert.deepEqual(
    DEPTH_OPTIONS.map((d) => [d.id, d.maxSources, d.hint]),
    [
      ["quick", 5, "up to 5 sources · about 1 min"],
      ["standard", 10, "up to 10 sources · 2–3 min"],
      ["deep", 14, "up to 14 sources · 3–5 min"],
    ]
  );

  // Lower cap (cap=10): deep reflects 10 instead of over-promising 14
  const capped10 = getDepthOptions({ quick: 5, standard: 10, deep: 10 });
  assert.equal(capped10.find((d) => d.id === "deep")?.hint, "up to 10 sources · 3–5 min");

  // Minimum cap (cap=2): all depths reflect 2
  const capped2 = getDepthOptions({ quick: 2, standard: 2, deep: 2 });
  assert.deepEqual(
    capped2.map((d) => d.maxSources),
    [2, 2, 2]
  );

  // Higher cap (cap=20): quick/standard consistent, deep reflects 20
  const capped20 = getDepthOptions({ quick: 5, standard: 10, deep: 20 });
  assert.deepEqual(
    capped20.map((d) => d.maxSources),
    [5, 10, 20]
  );

  // Loading & unavailable states must never present unconfirmed 5/10/14 numbers as active limits
  assert.equal(resolveDepthBudgetStatus(null, false), "loading");
  assert.equal(resolveDepthBudgetStatus(null, true), "unavailable");
  assert.equal(resolveDepthBudgetStatus({}, false), "unavailable");
  assert.equal(resolveDepthBudgetStatus({ depth_budgets: { quick: 2, standard: 2, deep: 2 } }, false), "ready");

  const loadingOpts = getDepthOptions(undefined, "loading");
  assert.deepEqual(
    loadingOpts.map((d) => [d.maxSources, d.hint]),
    [
      [null, "loading source limit · about 1 min"],
      [null, "loading source limit · 2–3 min"],
      [null, "loading source limit · 3–5 min"],
    ]
  );

  const unavailableOpts = getDepthOptions(undefined, "unavailable");
  assert.deepEqual(
    unavailableOpts.map((d) => [d.maxSources, d.hint]),
    [
      [null, "source limit unavailable · about 1 min"],
      [null, "source limit unavailable · 2–3 min"],
      [null, "source limit unavailable · 3–5 min"],
    ]
  );
  assert.deepEqual(getDepthOptions(), unavailableOpts);
});

test("ResearchForm hero and compact variants render effective API depth budgets and pending/unavailable states", async () => {
  const { ResearchForm } = await loadBundledComponent("src/components/ResearchForm.tsx");
  const baseProps = {
    topic: "",
    onTopicChange: () => {},
    options: { depth: "deep", enableSkeptic: true, useCache: true },
    onOptionsChange: () => {},
    onSubmit: () => {},
    depthBudgets: { quick: 5, standard: 10, deep: 10 },
    depthBudgetStatus: "ready",
  };

  const heroHtml = renderToStaticMarkup(React.createElement(ResearchForm, { ...baseProps, variant: "hero" }));
  assert.match(heroHtml, /up to 5 sources · about 1 min/);
  assert.match(heroHtml, /up to 10 sources · 2–3 min/);
  assert.match(heroHtml, /up to 10 sources · 3–5 min/);
  assert.doesNotMatch(heroHtml, /14 sources/);

  const compactHtml = renderToStaticMarkup(React.createElement(ResearchForm, { ...baseProps, variant: "compact" }));
  assert.match(compactHtml, /Thorough \(up to 10 sources · 3–5 min\)/);
  assert.doesNotMatch(compactHtml, /14 sources/);

  // Pending /api/health state (hero and compact): must show loading, never unconfirmed 5/10/14
  for (const variant of ["hero", "compact"]) {
    const loadingHtml = renderToStaticMarkup(
      React.createElement(ResearchForm, {
        ...baseProps,
        variant,
        depthBudgets: undefined,
        depthBudgetStatus: "loading",
      })
    );
    assert.match(loadingHtml, /loading source limit · about 1 min/);
    assert.match(loadingHtml, /loading source limit · 3–5 min/);
    assert.doesNotMatch(loadingHtml, /\b(5|10|14) sources\b/);
  }

  // Unavailable /api/health state (hero and compact): must show unavailable, never unconfirmed 5/10/14
  for (const variant of ["hero", "compact"]) {
    const unavailableHtml = renderToStaticMarkup(
      React.createElement(ResearchForm, {
        ...baseProps,
        variant,
        depthBudgets: undefined,
        depthBudgetStatus: "unavailable",
      })
    );
    assert.match(unavailableHtml, /source limit unavailable · about 1 min/);
    assert.match(unavailableHtml, /source limit unavailable · 3–5 min/);
    assert.doesNotMatch(unavailableHtml, /\b(5|10|14) sources\b/);
  }
});
