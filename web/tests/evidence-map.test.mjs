import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  applySelectionNodeChanges,
  areEvidenceMapColorsEqual,
  buildEvidenceMapElements,
  buildEvidenceMapInstanceKey,
  DEFAULT_EVIDENCE_MAP_VIEWPORT,
  EVIDENCE_MAP_ACCENT_TOKENS,
  EVIDENCE_MAP_THEME_TOKENS,
  resolveEvidenceMapColors,
  resolveInitialMapSelection,
  resolvePerReportMapState,
  syncSavedMapSelection,
} from "../src/lib/evidence-map.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");
const repoDir = path.resolve(webDir, "..");

function makeSyntheticReport(runId, labelPrefix) {
  return {
    run_id: runId,
    topic: `${labelPrefix} Topic`,
    depth: "standard",
    created_at: "2026-12-29T00:00:00Z",
    executive_summary: "Summary",
    overall_consensus: 0.7,
    sections: [],
    sources: [
      {
        source_id: "S1",
        url: "https://example.org/a",
        title: `${labelPrefix} Source 1`,
        domain: "example.org",
        source_type: "web",
        authority_tier: "SECONDARY_REPUTABLE",
        authority_score: 0.7,
        excerpt: "Quote A",
        full_text: "Quote A",
        published_date: null,
        retrieved_at: "2026-12-29T00:00:00Z",
      },
      {
        source_id: "S2",
        url: "https://example.org/b",
        title: `${labelPrefix} Source 2`,
        domain: "example.org",
        source_type: "web",
        authority_tier: "PRIMARY_ACADEMIC",
        authority_score: 0.9,
        excerpt: "Quote B",
        full_text: "Quote B",
        published_date: null,
        retrieved_at: "2026-12-29T00:00:00Z",
      },
    ],
    evidence_graph: {
      claims: [
        {
          claim_id: "C1",
          statement: `${labelPrefix} claim one`,
          source_id: "S1",
          verbatim_quote: "Quote A",
          quote_verified: true,
          receipt_source: "full_text",
          topic_cluster: `${labelPrefix} Cluster A`,
          confidence: 0.9,
          stance: "support",
        },
        {
          claim_id: "C2",
          statement: `${labelPrefix} claim two`,
          source_id: "S2",
          verbatim_quote: "Quote B",
          quote_verified: false,
          receipt_source: "excerpt",
          topic_cluster: `${labelPrefix} Cluster B`,
          confidence: 0.8,
          stance: "oppose",
        },
      ],
      edges: [
        {
          edge_id: "E1",
          source_claim_id: "C1",
          target_claim_id: "C2",
          relation: "contradicts",
          rationale: "Disagreement",
        },
        {
          edge_id: "E2",
          source_claim_id: "C2",
          target_claim_id: "C1",
          relation: "supersedes",
          rationale: "Updated figure",
        },
      ],
      conflicts: [
        {
          conflict_id: "K1",
          topic: `${labelPrefix} disagreement`,
          claim_a_ids: ["C1"],
          claim_b_ids: ["C2"],
          side_a_summary: "A",
          side_b_summary: "B",
          conflict_type: "unresolved_debate",
          explanation: "Different findings",
          resolution_verdict: null,
          tie_breaker_query: null,
          resolved: false,
        },
      ],
      clusters: [`${labelPrefix} Cluster A`, `${labelPrefix} Cluster B`],
    },
    steps: [],
    metrics: {
      total_duration_ms: 1000,
      llm_calls: 2,
      total_input_tokens: 100,
      total_output_tokens: 50,
      search_queries_total: 1,
      search_cache_hits: 0,
      page_cache_hits: 0,
      sources_collected: 2,
      claims_extracted: 2,
      claims_quote_verified: 1,
      conflicts_detected: 1,
      providers_used: ["mock"],
    },
    markdown: "",
  };
}

function extractCssVar(block, varName) {
  const re = new RegExp(`${varName}\\s*:\\s*([^;]+);`);
  const match = block.match(re);
  return match ? match[1].trim() : null;
}

async function loadBundledEvidenceGraphViewWithStub(capturedProps) {
  const scratchRoot = path.join(webDir, ".vite");
  fs.mkdirSync(scratchRoot, { recursive: true });
  const tmpDir = fs.mkdtempSync(path.join(scratchRoot, "ssr-map-"));
  const outFile = path.join(tmpDir, "bundle.mjs");
  const stubFile = path.join(tmpDir, "xyflow-stub.mjs");
  fs.writeFileSync(
    stubFile,
    `
import React from "react";
export const MarkerType = { ArrowClosed: "arrowclosed", Arrow: "arrow" };
export function Background(props) {
  return React.createElement("div", { "data-bg-color": props.bgColor, "data-dot-color": props.color });
}
export function Controls() {
  return React.createElement("div", { "data-controls": "true" });
}
export function ReactFlow(props) {
  globalThis.__EVIDENCE_MAP_CAPTURED__?.push(props);
  return React.createElement(
    "div",
    {
      className: "react-flow " + (props.colorMode || "light"),
      "data-color-mode": props.colorMode,
      "data-fit-view": String(Boolean(props.fitView)),
      "data-default-viewport": JSON.stringify(props.defaultViewport || null),
    },
    props.children
  );
}
`,
    "utf8"
  );
  globalThis.__EVIDENCE_MAP_CAPTURED__ = capturedProps;
  try {
    await esbuild.build({
      entryPoints: [path.join(webDir, "src/components/EvidenceGraphView.tsx")],
      bundle: true,
      format: "esm",
      platform: "node",
      jsx: "automatic",
      packages: "external",
      alias: {
        "@xyflow/react": stubFile,
      },
      outfile: outFile,
    });
    return await import(pathToFileURL(outFile).href);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

test("EVIDENCE_MAP theme and accent tokens stay 1:1 synchronized with web/src/index.css", () => {
  const css = fs.readFileSync(path.join(webDir, "src/index.css"), "utf8");
  const lightBlock = css.match(/:root,\s*\[data-theme="light"\]\s*\{([\s\S]*?)\}/)?.[1];
  const darkBlock = css.match(/\[data-theme="dark"\]\s*\{([\s\S]*?)\}/)?.[1];
  assert.ok(lightBlock && darkBlock, "Expected light and dark theme blocks in index.css");

  const varMap = [
    ["bg", "--bg"],
    ["surface", "--surface"],
    ["surface2", "--surface-2"],
    ["border", "--border-strong"],
    ["text", "--text"],
    ["muted", "--text-muted"],
    ["ok", "--ok-text"],
    ["caution", "--caution-text"],
    ["cautionBorder", "--caution-border"],
  ];

  for (const [tokenKey, cssVar] of varMap) {
    assert.equal(EVIDENCE_MAP_THEME_TOKENS.light[tokenKey], extractCssVar(lightBlock, cssVar));
    assert.equal(EVIDENCE_MAP_THEME_TOKENS.dark[tokenKey], extractCssVar(darkBlock, cssVar));
  }

  for (const mode of ["light", "dark"]) {
    for (const accent of ["blue", "ocean", "plum", "ink"]) {
      const re = new RegExp(`\\[data-theme="${mode}"\\]\\[data-accent="${accent}"\\]\\s*\\{([\\s\\S]*?)\\}`);
      const block = css.match(re)?.[1];
      assert.ok(block, `Expected CSS block for ${mode}/${accent}`);
      assert.equal(EVIDENCE_MAP_ACCENT_TOKENS[mode][accent], extractCssVar(block, "--accent"));
    }
  }
});

test("resolveEvidenceMapColors ignores stale DOM attributes during theme/accent switches and reads live vars once synced", () => {
  const prevGetComputedStyle = globalThis.getComputedStyle;
  try {
    // Simulate pre-effect DOM race: state switched to dark/plum, but <html> still has light/blue
    const staleRoot = {
      attrs: { "data-theme": "light", "data-accent": "blue" },
      getAttribute(name) {
        return this.attrs[name] ?? null;
      },
    };
    globalThis.getComputedStyle = () => ({
      getPropertyValue(name) {
        const staleLightVars = {
          "--bg": "#FAF9F7",
          "--surface": "#FFFFFF",
          "--accent": "#1D4ED8",
          "--text": "#18181B",
        };
        return staleLightVars[name] || "";
      },
    });

    const duringSwitch = resolveEvidenceMapColors("dark", "plum", staleRoot);
    assert.equal(duringSwitch.bg, "#121316");
    assert.equal(duringSwitch.surface, "#1A1C21");
    assert.equal(duringSwitch.text, "#F4F4F5");
    assert.equal(duringSwitch.accent, "#C084FC");
    assert.equal(duringSwitch.ok, "#86EFAC");

    // Once DOM attributes match the requested (theme, accent), live CSS variable overrides are respected
    staleRoot.attrs = { "data-theme": "dark", "data-accent": "plum" };
    globalThis.getComputedStyle = () => ({
      getPropertyValue(name) {
        const customDarkVars = {
          "--surface": "#1E2028",
          "--accent": "#D8B4FE",
        };
        return customDarkVars[name] || "";
      },
    });

    const afterSync = resolveEvidenceMapColors("dark", "plum", staleRoot);
    assert.equal(afterSync.surface, "#1E2028");
    assert.equal(afterSync.accent, "#D8B4FE");
    assert.equal(afterSync.text, "#F4F4F5");
    assert.equal(areEvidenceMapColorsEqual(duringSwitch, afterSync), false);
    assert.equal(areEvidenceMapColorsEqual(afterSync, { ...afterSync }), true);
  } finally {
    globalThis.getComputedStyle = prevGetComputedStyle;
  }
});

test("buildEvidenceMapElements applies current light/dark/accent colors and concrete SVG marker colors", () => {
  const report = makeSyntheticReport("run_alpha", "Alpha");
  const lightBlue = resolveEvidenceMapColors("light", "blue", null);
  const darkPlum = resolveEvidenceMapColors("dark", "plum", null);

  const builtLight = buildEvidenceMapElements({
    report,
    filter: "all",
    colors: lightBlue,
    selectedNodeId: "C1",
  });
  const builtDark = buildEvidenceMapElements({
    report,
    filter: "all",
    colors: darkPlum,
    selectedNodeId: "C1",
  });

  const lightClaimNode = builtLight.nodes.find((n) => n.id === "C1");
  const darkClaimNode = builtDark.nodes.find((n) => n.id === "C1");
  assert.equal(lightClaimNode.style.background, "#FFFFFF");
  assert.equal(darkClaimNode.style.background, "#1A1C21");
  assert.equal(lightClaimNode.selected, true);
  assert.equal(darkClaimNode.selected, true);

  const lightSupersedes = builtLight.edges.find((e) => e.id === "E2");
  const darkSupersedes = builtDark.edges.find((e) => e.id === "E2");
  assert.equal(lightSupersedes.style.stroke, "#1D4ED8");
  assert.equal(darkSupersedes.style.stroke, "#C084FC");
  assert.equal(lightSupersedes.markerEnd.color, "#1D4ED8");
  assert.equal(darkSupersedes.markerEnd.color, "#C084FC");
  assert.equal(lightSupersedes.labelBgStyle.fill, "#FFFFFF");
  assert.equal(darkSupersedes.labelBgStyle.fill, "#1A1C21");

  // SVG markerEnd colors must remain concrete values (never CSS var(...) inside SVG url(#...))
  for (const edge of [...builtLight.edges, ...builtDark.edges]) {
    assert.doesNotMatch(String(edge.markerEnd.color), /^var\(/);
  }
});

test("per-report instance key and view state reset across reports while retaining same-report interactions", () => {
  // 1. Instance key resets on run_id change, but stays identical on theme/accent changes
  const keyA = buildEvidenceMapInstanceKey("run_alpha", false, "all");
  const keyB = buildEvidenceMapInstanceKey("run_beta", false, "all");
  assert.notEqual(keyA, keyB);
  assert.equal(keyA, buildEvidenceMapInstanceKey("run_alpha", false, "all"));
  assert.notEqual(keyA, buildEvidenceMapInstanceKey("run_alpha", false, "disagreements"));
  assert.notEqual(keyA, buildEvidenceMapInstanceKey("run_alpha", true, "all"));

  // 2. Saved map viewport/filter/selection is retained for the same run_id and cleared on another run_id
  const savedForAlpha = {
    runId: "run_alpha",
    filter: "disagreements",
    viewport: { x: -210, y: -45, zoom: 1.3 },
    selectedNodeId: "C2",
  };
  assert.deepEqual(resolvePerReportMapState(savedForAlpha, "run_alpha"), {
    filter: "disagreements",
    viewport: { x: -210, y: -45, zoom: 1.3 },
    selectedNodeId: "C2",
  });
  assert.deepEqual(resolvePerReportMapState(savedForAlpha, "run_beta"), {
    filter: "all",
    viewport: null,
    selectedNodeId: undefined,
  });
  assert.deepEqual(resolvePerReportMapState(savedForAlpha, null), {
    filter: "all",
    viewport: null,
    selectedNodeId: undefined,
  });

  // Explicit deselection (null) is preserved across Map -> Sources -> Map and does not revert to old selectedClaimId
  const validClaims = new Set(["C1", "C2"]);
  const deselectedForAlpha = {
    runId: "run_alpha",
    filter: "all",
    viewport: { x: -40, y: 12, zoom: 1.1 },
    selectedNodeId: null,
  };
  const resolvedDeselected = resolvePerReportMapState(deselectedForAlpha, "run_alpha");
  assert.equal(resolvedDeselected.selectedNodeId, null);
  assert.equal(resolveInitialMapSelection(resolvedDeselected.selectedNodeId, "C1", validClaims), null);
  assert.equal(resolveInitialMapSelection("C2", "C1", validClaims), "C2");
  assert.equal(resolveInitialMapSelection(undefined, "C1", validClaims), "C1");

  // 3. Report B does not inherit Report A's selected claim even when both reports use claim_id "C1"
  const reportB = makeSyntheticReport("run_beta", "Beta");
  const builtB = buildEvidenceMapElements({
    report: reportB,
    filter: "all",
    colors: resolveEvidenceMapColors("dark", "ocean", null),
    selectedNodeId: null,
  });
  assert.equal(
    builtB.nodes.some((n) => n.selected === true),
    false
  );
});

test("EvidenceGraphView renders synchronized theme/accent props and retains vs resets viewport appropriately", async () => {
  const captured = [];
  const { EvidenceGraphView } = await loadBundledEvidenceGraphViewWithStub(captured);
  const reportA = makeSyntheticReport("run_alpha", "Alpha");
  const reportB = makeSyntheticReport("run_beta", "Beta");

  try {
    // Render Report A in dark/plum with retained same-report viewport and selected claim
    const retainedViewport = { x: -180, y: -24, zoom: 1.25 };
    const htmlDark = renderToStaticMarkup(
      React.createElement(EvidenceGraphView, {
        report: reportA,
        theme: "dark",
        accent: "plum",
        selectedClaimId: "C1",
        initialFilter: "disagreements",
        initialViewport: retainedViewport,
        onSelectSource: () => {},
      })
    );
    assert.match(htmlDark, /data-color-mode="dark"/);
    assert.match(htmlDark, /data-bg-color="#121316"/);
    assert.match(htmlDark, /data-dot-color="#434957"/);
    assert.equal(captured[0].colorMode, "dark");
    assert.equal(captured[0].fitView, false);
    assert.deepEqual(captured[0].defaultViewport, retainedViewport);
    assert.equal(captured[0].nodes.find((n) => n.id === "C1").selected, true);
    assert.equal(captured[0].edges.find((e) => e.id === "E2").style.stroke, "#C084FC");

    // Render Report B fresh (after navigating away from Report A): default viewport, no stale selection, light/ocean theme
    const htmlLight = renderToStaticMarkup(
      React.createElement(EvidenceGraphView, {
        report: reportB,
        theme: "light",
        accent: "ocean",
        selectedClaimId: null,
        initialFilter: "all",
        initialViewport: null,
        onSelectSource: () => {},
      })
    );
    assert.match(htmlLight, /data-color-mode="light"/);
    assert.match(htmlLight, /data-bg-color="#FAF9F7"/);
    assert.equal(captured[1].colorMode, "light");
    assert.deepEqual(captured[1].defaultViewport, DEFAULT_EVIDENCE_MAP_VIEWPORT);
    assert.equal(
      captured[1].nodes.some((n) => n.selected === true),
      false
    );
    assert.equal(captured[1].edges.find((e) => e.id === "E2").style.stroke, "#0E7490");
  } finally {
    delete globalThis.__EVIDENCE_MAP_CAPTURED__;
  }
});

test("applySelectionNodeChanges handles keyboard selection, switching, pane deselection, and ignores layout changes", () => {
  const validClaims = new Set(["C1", "C2"]);

  // Select via keyboard/pointer
  assert.equal(
    applySelectionNodeChanges(null, [{ type: "select", id: "C2", selected: true }], validClaims),
    "C2"
  );
  // Switch selection in either order inside the same change batch
  assert.equal(
    applySelectionNodeChanges(
      "C1",
      [
        { type: "select", id: "C1", selected: false },
        { type: "select", id: "C2", selected: true },
      ],
      validClaims
    ),
    "C2"
  );
  assert.equal(
    applySelectionNodeChanges(
      "C1",
      [
        { type: "select", id: "C2", selected: true },
        { type: "select", id: "C1", selected: false },
      ],
      validClaims
    ),
    "C2"
  );
  // Deselect on empty canvas click / keyboard deselect
  assert.equal(
    applySelectionNodeChanges("C2", [{ type: "select", id: "C2", selected: false }], validClaims),
    null
  );
  // Non-selection changes and non-claim nodes leave selection untouched
  assert.equal(
    applySelectionNodeChanges(
      "C1",
      [
        { type: "dimensions", id: "C1" },
        { type: "position", id: "C1" },
        { type: "remove", id: "C1" },
        { type: "select", id: "cluster-0", selected: true },
      ],
      validClaims
    ),
    "C1"
  );
});

test("EvidenceGraphView wires controlled onNodesChange, persists deselection across tab switches, and opens Source Drawer on click", async () => {
  const captured = [];
  const { EvidenceGraphView } = await loadBundledEvidenceGraphViewWithStub(captured);
  const reportA = makeSyntheticReport("run_alpha", "Alpha");
  const savedStates = [];
  const openedSources = [];

  try {
    renderToStaticMarkup(
      React.createElement(EvidenceGraphView, {
        report: reportA,
        theme: "dark",
        accent: "blue",
        selectedClaimId: "C1",
        initialFilter: "all",
        initialViewport: { x: -50, y: 10, zoom: 1.05 },
        onViewStateChange: (next) => savedStates.push(next),
        onSelectSource: (sid, cid) => openedSources.push([sid, cid]),
      })
    );

    const flowProps = captured[0];
    assert.equal(typeof flowProps.onNodesChange, "function");
    assert.equal(typeof flowProps.onPaneClick, "function");
    assert.equal(typeof flowProps.onNodeClick, "function");
    assert.equal(flowProps.nodes.find((n) => n.id === "C1").selected, true);

    // Keyboard select C2 via controlled onNodesChange persists selectedNodeId: "C2"
    flowProps.onNodesChange([
      { type: "select", id: "C1", selected: false },
      { type: "select", id: "C2", selected: true },
    ]);
    assert.equal(savedStates.at(-1).runId, "run_alpha");
    assert.equal(savedStates.at(-1).selectedNodeId, "C2");

    // Canvas deselection via onNodesChange persists explicit selectedNodeId: null
    flowProps.onNodesChange([{ type: "select", id: "C1", selected: false }]);
    assert.equal(savedStates.at(-1).runId, "run_alpha");
    assert.equal(savedStates.at(-1).selectedNodeId, null);

    // Clicking a claim node still opens Source Drawer and persists that claim selection
    flowProps.onNodeClick({}, { id: "C2" });
    assert.deepEqual(openedSources, [["S2", "C2"]]);
    assert.equal(savedStates.at(-1).selectedNodeId, "C2");

    // Re-mounting after Map -> Sources -> Map with explicit initialSelectedNodeId: null does NOT revive stale selectedClaimId "C1"
    renderToStaticMarkup(
      React.createElement(EvidenceGraphView, {
        report: reportA,
        theme: "dark",
        accent: "blue",
        selectedClaimId: "C1",
        initialFilter: "all",
        initialViewport: { x: -50, y: 10, zoom: 1.05 },
        initialSelectedNodeId: null,
        onSelectSource: () => {},
      })
    );
    assert.equal(
      captured[1].nodes.some((n) => n.selected === true),
      false
    );
  } finally {
    delete globalThis.__EVIDENCE_MAP_CAPTURED__;
  }
});

test("syncSavedMapSelection keeps Map and Source Drawer claim selection in sync without clearing on tab switch", async () => {
  const captured = [];
  const { EvidenceGraphView } = await loadBundledEvidenceGraphViewWithStub(captured);
  const reportA = makeSyntheticReport("run_alpha", "Alpha");
  const viewportA = { x: -120, y: 24, zoom: 1.15 };

  try {
    // 1. User selects C1 in Map (saving viewport + selectedNodeId: "C1") -> Sources opens
    let savedMapState = {
      runId: "run_alpha",
      filter: "disagreements",
      viewport: viewportA,
      selectedNodeId: "C1",
    };

    // 2. User selects C2 explicitly in Source Drawer -> saved map state updates to C2 while keeping viewport & filter
    savedMapState = syncSavedMapSelection(savedMapState, "run_alpha", "C2");
    assert.deepEqual(savedMapState, {
      runId: "run_alpha",
      filter: "disagreements",
      viewport: viewportA,
      selectedNodeId: "C2",
    });

    // Returning to Map renders C2 selected (not stale C1) and keeps the saved viewport
    const resolvedAfterSelect = resolvePerReportMapState(savedMapState, "run_alpha");
    renderToStaticMarkup(
      React.createElement(EvidenceGraphView, {
        report: reportA,
        theme: "dark",
        accent: "blue",
        selectedClaimId: "C2",
        initialFilter: resolvedAfterSelect.filter,
        initialViewport: resolvedAfterSelect.viewport,
        initialSelectedNodeId: resolvedAfterSelect.selectedNodeId,
        onSelectSource: () => {},
      })
    );
    assert.equal(captured[0].nodes.find((n) => n.id === "C2").selected, true);
    assert.equal(captured[0].nodes.find((n) => n.id === "C1").selected, false);
    assert.deepEqual(captured[0].defaultViewport, viewportA);

    // 3. User toggles off C2 in Source Drawer (explicit null) -> saved map state updates to null
    savedMapState = syncSavedMapSelection(savedMapState, "run_alpha", null);
    assert.equal(savedMapState.selectedNodeId, null);
    const resolvedAfterDeselect = resolvePerReportMapState(savedMapState, "run_alpha");
    renderToStaticMarkup(
      React.createElement(EvidenceGraphView, {
        report: reportA,
        theme: "dark",
        accent: "blue",
        selectedClaimId: null,
        initialFilter: resolvedAfterDeselect.filter,
        initialViewport: resolvedAfterDeselect.viewport,
        initialSelectedNodeId: resolvedAfterDeselect.selectedNodeId,
        onSelectSource: () => {},
      })
    );
    assert.equal(
      captured[1].nodes.some((n) => n.selected === true),
      false
    );

    // 4. Plain source list browse / tab switch (claimId === undefined) preserves existing Map selection
    savedMapState = { ...savedMapState, selectedNodeId: "C2" };
    assert.deepEqual(syncSavedMapSelection(savedMapState, "run_alpha", undefined), savedMapState);

    // 5. Explicit claim selection on a different run_id never carries over the prior run's viewport/filter
    const syncedForBeta = syncSavedMapSelection(savedMapState, "run_beta", "C1");
    assert.deepEqual(syncedForBeta, {
      runId: "run_beta",
      filter: "all",
      viewport: null,
      selectedNodeId: "C1",
    });
  } finally {
    delete globalThis.__EVIDENCE_MAP_CAPTURED__;
  }
});

test("packaged static bundle includes synchronized Evidence Map theme/accent tokens and per-report keying", () => {
  const assetsDir = path.join(repoDir, "src", "evidentia", "api", "static", "assets");
  const jsFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".js"));
  assert.ok(jsFiles.length > 0);
  const combined = jsFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");
  assert.match(combined, /#C084FC/);
  assert.match(combined, /#1A1C21/);
  assert.match(combined, /colorMode/);
  assert.match(combined, /onMoveEnd/);
  assert.match(combined, /onNodesChange/);
});
