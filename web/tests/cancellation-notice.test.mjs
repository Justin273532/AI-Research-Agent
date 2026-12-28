import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";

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

test("RunProgress clearly communicates cooperative stop and possible incurred provider usage", async () => {
  const { RunProgress } = await loadBundledComponent("src/components/RunProgress.tsx");
  const baseProps = {
    topic: "Solid-state battery progress",
    stage: "search",
    message: "Searching sources...",
    steps: [],
    conflicts: [],
    startedAt: Date.now() - 3000,
    error: null,
    reconnecting: false,
    onCancel: () => {},
    onRetry: () => {},
    onEdit: () => {},
  };

  const cancellingHtml = renderToStaticMarkup(
    React.createElement(RunProgress, { ...baseProps, phase: "cancelling" })
  );
  assert.match(cancellingHtml, /Stopping…/);
  assert.match(cancellingHtml, /already sent to AI or search providers/i);
  assert.match(cancellingHtml, /provider usage/i);

  const cancelledHtml = renderToStaticMarkup(
    React.createElement(RunProgress, { ...baseProps, phase: "cancelled" })
  );
  assert.match(cancelledHtml, /Cancelled/);
  assert.match(cancelledHtml, /No report was saved/i);
  assert.match(cancelledHtml, /no further steps were started/i);
  assert.match(cancelledHtml, /already in flight before stopping may still count toward usage/i);
});

test("Packaged static frontend bundle contains the updated cancellation usage disclosure", () => {
  const assetsDir = path.join(repoDir, "src", "evidentia", "api", "static", "assets");
  const jsFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".js"));
  assert.ok(jsFiles.length > 0, "Expected at least one packaged JS asset");
  const combined = jsFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");
  assert.match(combined, /already in flight before stopping may still count toward usage/i);
  assert.match(combined, /already sent to AI or search providers/i);
});
