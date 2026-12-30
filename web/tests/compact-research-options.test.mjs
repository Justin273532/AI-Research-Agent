import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  buildResearchStartPayload,
  DEFAULT_RESEARCH_OPTIONS,
  loadResearchOptions,
  parseStoredResearchOptions,
  RESEARCH_OPTIONS_STORAGE_KEY,
  saveResearchOptions,
} from "../src/lib/research-options.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");
const repoDir = path.resolve(webDir, "..");

async function loadBundledResearchForm() {
  const scratchRoot = path.join(webDir, ".vite");
  fs.mkdirSync(scratchRoot, { recursive: true });
  const tmpDir = fs.mkdtempSync(path.join(scratchRoot, "ssr-form-"));
  const outFile = path.join(tmpDir, "bundle.mjs");
  try {
    await esbuild.build({
      entryPoints: [path.join(webDir, "src/components/ResearchForm.tsx")],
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

test("research options persist across reload/navigation and build accurate API payloads", () => {
  const backing = new Map();
  const mockStorage = {
    getItem: (k) => (backing.has(k) ? backing.get(k) : null),
    setItem: (k, v) => backing.set(k, String(v)),
  };

  // Defaults when empty
  assert.deepEqual(loadResearchOptions(mockStorage), DEFAULT_RESEARCH_OPTIONS);

  // Persisting non-default preferences survives reload
  const custom = { depth: "deep", enableSkeptic: false, useCache: false };
  assert.equal(saveResearchOptions(custom, mockStorage), true);
  assert.ok(backing.has(RESEARCH_OPTIONS_STORAGE_KEY));
  assert.deepEqual(loadResearchOptions(mockStorage), custom);

  // Submitted payload matches exact active options
  assert.deepEqual(buildResearchStartPayload("  Battery recycling  ", custom), {
    topic: "Battery recycling",
    depth: "deep",
    use_cache: false,
    enable_skeptic: false,
  });

  // One-off override (e.g. rerun fresh) does not mutate persisted options
  const savedCopy = { ...custom, useCache: true };
  assert.deepEqual(buildResearchStartPayload("Topic", savedCopy, { useCache: false }), {
    topic: "Topic",
    depth: "deep",
    use_cache: false,
    enable_skeptic: false,
  });
  assert.equal(savedCopy.useCache, true);

  // Malformed storage or restricted private-mode storage falls back safely
  assert.deepEqual(parseStoredResearchOptions("{invalid"), DEFAULT_RESEARCH_OPTIONS);
  assert.deepEqual(parseStoredResearchOptions(JSON.stringify({ depth: "bogus" })), DEFAULT_RESEARCH_OPTIONS);
  const throwingStorage = {
    getItem() {
      throw new Error("SecurityError");
    },
    setItem() {
      throw new Error("SecurityError");
    },
  };
  assert.deepEqual(loadResearchOptions(throwingStorage), DEFAULT_RESEARCH_OPTIONS);
  assert.equal(saveResearchOptions(custom, throwingStorage), false);
});

test("compact and hero ResearchForm variants expose identical active skeptic and cache settings", async () => {
  const { ResearchForm } = await loadBundledResearchForm();

  // Case 1: Both options enabled (defaults)
  const bothOn = { depth: "standard", enableSkeptic: true, useCache: true };
  for (const variant of ["hero", "compact"]) {
    const html = renderToStaticMarkup(
      React.createElement(ResearchForm, {
        topic: "Quantum error correction",
        onTopicChange: () => {},
        options: bothOn,
        onOptionsChange: () => {},
        onSubmit: () => {},
        depthBudgets: { quick: 5, standard: 10, deep: 14 },
        depthBudgetStatus: "ready",
        variant,
      })
    );
    assert.match(html, /Search for opposing evidence/);
    assert.match(html, /Reuse recent results/);
    const checkedMatches = html.match(/type="checkbox"[^>]*checked=""/g) || [];
    assert.equal(checkedMatches.length, 2, `${variant} should have 2 checked checkboxes`);
  }

  // Case 2: Both options disabled (non-default) -> compact form clearly surfaces Off / Fresh states
  const bothOff = { depth: "quick", enableSkeptic: false, useCache: false };
  const heroOffHtml = renderToStaticMarkup(
    React.createElement(ResearchForm, {
      topic: "Quantum error correction",
      onTopicChange: () => {},
      options: bothOff,
      onOptionsChange: () => {},
      onSubmit: () => {},
      depthBudgets: { quick: 5, standard: 10, deep: 14 },
      depthBudgetStatus: "ready",
      variant: "hero",
    })
  );
  const compactOffHtml = renderToStaticMarkup(
    React.createElement(ResearchForm, {
      topic: "Quantum error correction",
      onTopicChange: () => {},
      options: bothOff,
      onOptionsChange: () => {},
      onSubmit: () => {},
      depthBudgets: { quick: 5, standard: 10, deep: 14 },
      depthBudgetStatus: "ready",
      variant: "compact",
    })
  );

  assert.equal((heroOffHtml.match(/type="checkbox"[^>]*checked=""/g) || []).length, 0);
  assert.equal((compactOffHtml.match(/type="checkbox"[^>]*checked=""/g) || []).length, 0);
  assert.match(compactOffHtml, /role="group" aria-label="Research options"/);
  assert.match(compactOffHtml, /· Off/);
  assert.match(compactOffHtml, /· Fresh/);
  assert.match(compactOffHtml, /w-full sm:w-auto/);
  assert.match(compactOffHtml, /flex-wrap/);
});

test("packaged static bundle includes compact ResearchForm active option controls", () => {
  const assetsDir = path.join(repoDir, "src", "evidentia", "api", "static", "assets");
  const jsFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".js"));
  assert.ok(jsFiles.length > 0);
  const bundle = jsFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");
  assert.match(bundle, /Research options/);
  assert.match(bundle, /Search for opposing evidence/);
  assert.match(bundle, /Reuse recent results/);
});
