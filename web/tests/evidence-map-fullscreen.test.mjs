import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  getFocusableElements,
  handleModalTabKey,
  lockBackgroundForModal,
  restoreFocusIfConnected,
} from "../src/lib/modal-a11y.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");
const repoDir = path.resolve(webDir, "..");

function makeFocusableButton(label, options = {}) {
  const attrs = new Map(Object.entries(options.attrs || {}));
  return {
    label,
    focusedCount: 0,
    hidden: Boolean(options.hidden),
    isConnected: options.isConnected ?? true,
    tabIndex: options.tabIndex ?? 0,
    focus() {
      this.focusedCount += 1;
    },
    hasAttribute(name) {
      return attrs.has(name);
    },
    getAttribute(name) {
      return attrs.has(name) ? attrs.get(name) : null;
    },
  };
}

function makeFakeElement(tagName, initialAttrs = {}, initialInert = false) {
  const attrs = new Map(Object.entries(initialAttrs));
  return {
    tagName,
    inert: initialInert,
    style: { overflow: "", overscrollBehavior: "" },
    getAttribute(name) {
      return attrs.has(name) ? attrs.get(name) : null;
    },
    setAttribute(name, value) {
      attrs.set(name, String(value));
    },
    removeAttribute(name) {
      attrs.delete(name);
    },
  };
}

test("handleModalTabKey traps Tab and Shift+Tab within modal dialog and handles outside focus", () => {
  const closeBtn = makeFocusableButton("close");
  const filterAll = makeFocusableButton("all");
  const disabledBtn = makeFocusableButton("disabled", { attrs: { disabled: "" } });
  const hiddenBtn = makeFocusableButton("hidden", { hidden: true });
  const ariaHiddenBtn = makeFocusableButton("aria-hidden", { attrs: { "aria-hidden": "true" } });
  const lastControl = makeFocusableButton("fit-view");
  const allNodes = [closeBtn, filterAll, disabledBtn, hiddenBtn, ariaHiddenBtn, lastControl];

  const container = {
    focusedCount: 0,
    focus() {
      this.focusedCount += 1;
    },
    querySelectorAll() {
      return allNodes;
    },
    contains(node) {
      return allNodes.includes(node);
    },
  };

  const focusables = getFocusableElements(container);
  assert.deepEqual(
    focusables.map((el) => el.label),
    ["close", "all", "fit-view"]
  );

  // Tab on last element wraps to first
  let prevented = false;
  assert.equal(
    handleModalTabKey({ key: "Tab", shiftKey: false, preventDefault: () => (prevented = true) }, container, lastControl),
    true
  );
  assert.equal(prevented, true);
  assert.equal(closeBtn.focusedCount, 1);

  // Shift+Tab on first element wraps to last
  prevented = false;
  assert.equal(
    handleModalTabKey({ key: "Tab", shiftKey: true, preventDefault: () => (prevented = true) }, container, closeBtn),
    true
  );
  assert.equal(prevented, true);
  assert.equal(lastControl.focusedCount, 1);

  // Tab in the middle lets native focus advance without intercepting
  prevented = false;
  assert.equal(
    handleModalTabKey({ key: "Tab", shiftKey: false, preventDefault: () => (prevented = true) }, container, filterAll),
    false
  );
  assert.equal(prevented, false);

  // If focus somehow escaped outside the container, Tab pulls it back inside
  const outsideNode = makeFocusableButton("outside-header-link");
  prevented = false;
  assert.equal(
    handleModalTabKey({ key: "Tab", shiftKey: false, preventDefault: () => (prevented = true) }, container, outsideNode),
    true
  );
  assert.equal(prevented, true);
  assert.equal(closeBtn.focusedCount, 2);

  // Non-Tab keys are untouched
  assert.equal(
    handleModalTabKey({ key: "Escape", preventDefault: () => (prevented = true) }, container, closeBtn),
    false
  );

  // Empty focusable container traps Tab on container itself
  const emptyContainer = {
    focusedCount: 0,
    focus() {
      this.focusedCount += 1;
    },
    querySelectorAll() {
      return [];
    },
    contains() {
      return false;
    },
  };
  prevented = false;
  assert.equal(
    handleModalTabKey({ key: "Tab", preventDefault: () => (prevented = true) }, emptyContainer, null),
    true
  );
  assert.equal(prevented, true);
  assert.equal(emptyContainer.focusedCount, 1);
});

test("lockBackgroundForModal locks scroll, marks body siblings inert/aria-hidden, and restores cleanly on close", () => {
  const rootDiv = makeFakeElement("DIV");
  const existingHidden = makeFakeElement("DIV", { "aria-hidden": "true" }, true);
  const scriptTag = makeFakeElement("SCRIPT");
  const dialogHost = makeFakeElement("DIV");

  const doc = {
    documentElement: { style: { overflow: "auto" } },
    body: {
      style: { overflow: "scroll", overscrollBehavior: "auto" },
      children: [rootDiv, existingHidden, scriptTag, dialogHost],
    },
  };

  const unlock = lockBackgroundForModal(dialogHost, doc);

  assert.equal(doc.body.style.overflow, "hidden");
  assert.equal(doc.body.style.overscrollBehavior, "contain");
  assert.equal(doc.documentElement.style.overflow, "hidden");

  assert.equal(rootDiv.getAttribute("aria-hidden"), "true");
  assert.equal(rootDiv.inert, true);
  assert.equal(dialogHost.getAttribute("aria-hidden"), null);
  assert.equal(dialogHost.inert, false);
  assert.equal(scriptTag.getAttribute("aria-hidden"), null);

  // Releasing restores exact prior values (including preserving pre-existing aria-hidden/inert)
  unlock();
  assert.equal(doc.body.style.overflow, "scroll");
  assert.equal(doc.body.style.overscrollBehavior, "auto");
  assert.equal(doc.documentElement.style.overflow, "auto");
  assert.equal(rootDiv.getAttribute("aria-hidden"), null);
  assert.equal(rootDiv.inert, false);
  assert.equal(existingHidden.getAttribute("aria-hidden"), "true");
  assert.equal(existingHidden.inert, true);

  // Idempotent second call does not clobber subsequent styles
  doc.body.style.overflow = "clip";
  unlock();
  assert.equal(doc.body.style.overflow, "clip");
});

test("restoreFocusIfConnected focuses connected triggers and skips detached elements", () => {
  const connected = makeFocusableButton("trigger", { isConnected: true });
  const detached = makeFocusableButton("stale", { isConnected: false });
  assert.equal(restoreFocusIfConnected(connected), true);
  assert.equal(connected.focusedCount, 1);
  assert.equal(restoreFocusIfConnected(detached), false);
  assert.equal(detached.focusedCount, 0);
  assert.equal(restoreFocusIfConnected(null), false);
});

test("CSS keyframes clear residual transform and fullscreen overlay supports 100dvh and prefers-reduced-motion", () => {
  const css = fs.readFileSync(path.join(webDir, "src/index.css"), "utf8");

  // Ancestor entrance animations must end at transform: none so they do not trap fixed overlays
  assert.match(css, /@keyframes viewEnter\s*\{[^\n]*to\s*\{\s*opacity:\s*1;\s*transform:\s*none;\s*\}/);
  assert.match(css, /@keyframes panelFade\s*\{[^\n]*to\s*\{\s*opacity:\s*1;\s*transform:\s*none;\s*\}/);
  assert.match(css, /@keyframes itemEnter\s*\{[^\n]*to\s*\{\s*opacity:\s*1;\s*transform:\s*none;\s*\}/);

  // Dedicated fullscreen overlay uses fixed inset: 0, 100dvh, overscroll containment, and no transform
  const overlayBlock = css.match(/\.evidence-map-fullscreen\s*\{([\s\S]*?)\}/)?.[1];
  assert.ok(overlayBlock, "Expected .evidence-map-fullscreen rule in index.css");
  assert.match(overlayBlock, /position:\s*fixed;/);
  assert.match(overlayBlock, /inset:\s*0;/);
  assert.match(overlayBlock, /height:\s*100dvh;/);
  assert.match(overlayBlock, /overscroll-behavior:\s*contain;/);
  assert.doesNotMatch(overlayBlock, /transform:/);

  // Reduced-motion media query disables fullscreen overlay animation too
  const reducedBlock = css.match(/@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{([\s\S]*?)\n\}/)?.[1];
  assert.ok(reducedBlock, "Expected prefers-reduced-motion block in index.css");
  assert.match(reducedBlock, /\.evidence-map-fullscreen/);
});

test("EvidenceGraphView portals fullscreen overlay to document.body, guards global / shortcut, and uses min-h-0 flex layout", async () => {
  const source = fs.readFileSync(path.join(webDir, "src/components/EvidenceGraphView.tsx"), "utf8");
  assert.match(source, /createPortal\(/);
  assert.match(source, /document\.body/);
  assert.match(source, /lockBackgroundForModal/);
  assert.match(source, /handleModalTabKey/);
  assert.match(source, /restoreFocusIfConnected/);
  assert.match(source, /flex-1 min-h-0/);
  assert.match(source, /aria-modal="true"/);
  assert.match(source, /aria-labelledby=\{dialogTitleId\}/);
  assert.match(source, /addEventListener\("keydown",\s*onKeyDown,\s*true\)/);

  const appSource = fs.readFileSync(path.join(webDir, "src/App.tsx"), "utf8");
  assert.match(appSource, /querySelector\('\[role="dialog"\]\[aria-modal="true"\]'\)/);

  // Verify inline trigger renders accessible Full screen button cleanly in SSR
  const scratchRoot = path.join(webDir, ".vite");
  fs.mkdirSync(scratchRoot, { recursive: true });
  const tmpDir = fs.mkdtempSync(path.join(scratchRoot, "ssr-fs-"));
  const outFile = path.join(tmpDir, "bundle.mjs");
  const stubFile = path.join(tmpDir, "xyflow-stub.mjs");
  fs.writeFileSync(
    stubFile,
    `
import React from "react";
export const MarkerType = { ArrowClosed: "arrowclosed" };
export function Background() { return React.createElement("div"); }
export function Controls() { return React.createElement("div"); }
export function ReactFlow(props) { return React.createElement("div", { className: "react-flow" }, props.children); }
`,
    "utf8"
  );
  try {
    await esbuild.build({
      entryPoints: [path.join(webDir, "src/components/EvidenceGraphView.tsx")],
      bundle: true,
      format: "esm",
      platform: "node",
      jsx: "automatic",
      packages: "external",
      alias: { "@xyflow/react": stubFile },
      outfile: outFile,
    });
    const { EvidenceGraphView } = await import(pathToFileURL(outFile).href);
    const html = renderToStaticMarkup(
      React.createElement(EvidenceGraphView, {
        report: {
          run_id: "run_fs",
          topic: "Fullscreen test",
          depth: "quick",
          created_at: "2026-12-29T00:00:00Z",
          executive_summary: "",
          overall_consensus: 1,
          sections: [],
          sources: [],
          evidence_graph: { claims: [], edges: [], conflicts: [], clusters: [] },
          steps: [],
          metrics: {
            total_duration_ms: 0,
            llm_calls: 0,
            total_input_tokens: 0,
            total_output_tokens: 0,
            search_queries_total: 0,
            search_cache_hits: 0,
            page_cache_hits: 0,
            sources_collected: 0,
            claims_extracted: 0,
            claims_quote_verified: 0,
            conflicts_detected: 0,
            providers_used: [],
          },
          markdown: "",
        },
        theme: "light",
        accent: "blue",
        onSelectSource: () => {},
      })
    );
    assert.match(html, /Full screen/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("packaged static CSS and JS bundles include fullscreen portal overlay and reduced-motion rules", () => {
  const assetsDir = path.join(repoDir, "src", "evidentia", "api", "static", "assets");
  const jsFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".js"));
  const cssFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".css"));
  assert.ok(jsFiles.length > 0 && cssFiles.length > 0);
  const js = jsFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");
  const css = cssFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");

  assert.match(js, /evidence-map-fullscreen/);
  assert.match(js, /Close full screen evidence map/);
  assert.match(js, /overscrollBehavior/);
  assert.match(css, /\.evidence-map-fullscreen/);
  assert.match(css, /100dvh/);
});
