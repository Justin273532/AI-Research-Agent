import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "esbuild";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  buildReceiptHighlightLabel,
  focusOpenedDialog,
  focusSourceReceiptTarget,
  handlePopoverDialogKeyDown,
  handleReceiptHighlightKeyDown,
  isOutsidePopoverTarget,
  isReceiptActivationKey,
  nextReceiptSelection,
  restoreDialogTriggerFocus,
} from "../src/lib/interaction-a11y.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");
const repoDir = path.resolve(webDir, "..");

async function loadBundledComponent(entryRelativePath) {
  const scratchRoot = path.join(webDir, ".vite");
  fs.mkdirSync(scratchRoot, { recursive: true });
  const tmpDir = fs.mkdtempSync(path.join(scratchRoot, "ssr-a11y-"));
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

function makeSourceReport() {
  return {
    run_id: "run_a11y_1",
    topic: "Keyboard and Screen-Reader Access Report",
    depth: "standard",
    created_at: "2026-12-30T00:00:00Z",
    executive_summary: "Verified finding [S1].",
    overall_consensus: 0.85,
    sections: [
      {
        section_id: "sec_1",
        heading: "Findings",
        content_markdown: "Solid-state cells reached 400 Wh/kg [S1].",
        source_ids: ["S1"],
        claim_ids: ["C1", "C2"],
        consensus_score: 0.85,
        contested: false,
      },
    ],
    sources: [
      {
        source_id: "S1",
        url: "https://example.org/study",
        title: "Battery Benchmark Study",
        domain: "example.org",
        provider: "tavily",
        authority_tier: "PRIMARY_ACADEMIC",
        authority_score: 0.95,
        published_date: "2026-02-10",
        date_provenance: "published",
        full_text:
          "Laboratory prototypes reached 400 Wh/kg during testing. Unchecked commentary mentioned 600 Wh/kg targets.",
        excerpt: "Laboratory prototypes reached 400 Wh/kg during testing.",
        from_cache: false,
        word_count: 15,
      },
    ],
    evidence_graph: {
      claims: [
        {
          claim_id: "C1",
          source_id: "S1",
          statement: "Prototypes achieved 400 Wh/kg in laboratory tests.",
          verbatim_quote: "Laboratory prototypes reached 400 Wh/kg during testing",
          quote_verified: true,
          receipt_source: "full_text",
          topic_cluster: "Density",
          confidence: 0.92,
          stance: "support",
          verification_note: "",
        },
        {
          claim_id: "C2",
          source_id: "S1",
          statement: "Future targets may reach 600 Wh/kg.",
          verbatim_quote: "Unchecked commentary mentioned 600 Wh/kg targets",
          quote_verified: false,
          receipt_source: "none",
          topic_cluster: "Density",
          confidence: 0.4,
          stance: "neutral",
          verification_note: "Needs verification against primary table.",
        },
      ],
      edges: [],
      conflicts: [],
      clusters: ["Density"],
    },
    steps: [],
    metrics: {
      total_duration_ms: 900,
      llm_calls: 2,
      total_input_tokens: 120,
      total_output_tokens: 60,
      search_queries_total: 1,
      search_cache_hits: 0,
      page_cache_hits: 0,
      sources_collected: 1,
      claims_extracted: 2,
      claims_quote_verified: 1,
      conflicts_detected: 0,
      providers_used: ["mock"],
    },
    markdown: "",
  };
}

test("keyboard receipt activation matches pointer click for Enter and Space without scrolling", () => {
  assert.equal(isReceiptActivationKey("Enter"), true);
  assert.equal(isReceiptActivationKey(" "), true);
  assert.equal(isReceiptActivationKey("Spacebar"), true);
  assert.equal(isReceiptActivationKey("Escape"), false);
  assert.equal(isReceiptActivationKey("Tab"), false);

  const selected = [];
  let current = null;
  const activate = (cid) => {
    current = nextReceiptSelection(current, cid);
    selected.push(current);
  };

  // Pointer click selects C1
  activate("C1");
  assert.equal(current, "C1");

  // Space toggles C1 off and calls preventDefault so the drawer does not scroll
  let spacePrevented = false;
  assert.equal(
    handleReceiptHighlightKeyDown({ key: " ", preventDefault: () => (spacePrevented = true) }, "C1", activate),
    true
  );
  assert.equal(spacePrevented, true);
  assert.equal(current, null);

  // Enter selects C2
  let enterPrevented = false;
  assert.equal(
    handleReceiptHighlightKeyDown({ key: "Enter", preventDefault: () => (enterPrevented = true) }, "C2", activate),
    true
  );
  assert.equal(enterPrevented, true);
  assert.equal(current, "C2");

  // Key repeat prevents scroll on Space without re-toggling selection
  let repeatPrevented = false;
  assert.equal(
    handleReceiptHighlightKeyDown(
      { key: " ", repeat: true, preventDefault: () => (repeatPrevented = true) },
      "C2",
      activate
    ),
    true
  );
  assert.equal(repeatPrevented, true);
  assert.equal(current, "C2");

  // Modified shortcut keys are ignored
  let ctrlPrevented = false;
  assert.equal(
    handleReceiptHighlightKeyDown(
      { key: "Enter", ctrlKey: true, preventDefault: () => (ctrlPrevented = true) },
      "C1",
      activate
    ),
    false
  );
  assert.equal(ctrlPrevented, false);
  assert.equal(current, "C2");

  // Non-activation key does nothing and does not prevent default
  let arrowPrevented = false;
  assert.equal(
    handleReceiptHighlightKeyDown(
      { key: "ArrowDown", preventDefault: () => (arrowPrevented = true) },
      "C1",
      activate
    ),
    false
  );
  assert.equal(arrowPrevented, false);
  assert.equal(current, "C2");
  assert.deepEqual(selected, ["C1", null, "C2"]);
});

test("buildReceiptHighlightLabel produces distinct meaningful screen-reader names", () => {
  const verifiedLabel = buildReceiptHighlightLabel(
    "Laboratory prototypes reached 400 Wh/kg during testing",
    { statement: "Prototypes achieved 400 Wh/kg in laboratory tests." },
    true
  );
  assert.match(verifiedLabel, /^Verified quote:/);
  assert.match(verifiedLabel, /400 Wh\/kg/);
  assert.match(verifiedLabel, /Key point: Prototypes achieved 400 Wh\/kg/);

  const unverifiedLabel = buildReceiptHighlightLabel(
    "Unchecked commentary mentioned 600 Wh/kg targets",
    { statement: "Future targets may reach 600 Wh/kg." },
    false
  );
  assert.match(unverifiedLabel, /^Unverified passage:/);
  assert.match(unverifiedLabel, /600 Wh\/kg/);
  assert.match(unverifiedLabel, /Key point: Future targets/);

  const longQuote = "word ".repeat(60);
  const compact = buildReceiptHighlightLabel(longQuote, undefined, true);
  assert.ok(compact.length < 140, `Expected compact accessible name, got length ${compact.length}`);
  assert.match(compact, /…"/);
});

test("settings and popover dialog open/close/Escape/Tab focus behavior works deterministically", () => {
  const triggerBtn = makeFocusableButton("settings-trigger");
  const closeBtn = makeFocusableButton("close-settings");
  const lightBtn = makeFocusableButton("theme-light");
  const clearBtn = makeFocusableButton("clear-cache");
  const disabledClearBtn = makeFocusableButton("clear-cache-loading", { attrs: { disabled: "" } });
  const nodes = [closeBtn, lightBtn, clearBtn, disabledClearBtn];

  const dialogContainer = {
    focusedCount: 0,
    focus() {
      this.focusedCount += 1;
    },
    querySelectorAll() {
      return nodes;
    },
    contains(node) {
      return nodes.includes(node);
    },
  };

  // Opening dialog focuses preferred close control
  assert.equal(focusOpenedDialog(dialogContainer, closeBtn), true);
  assert.equal(closeBtn.focusedCount, 1);

  // Tab on last enabled element wraps to closeBtn, skipping disabled button
  let prevented = false;
  assert.equal(
    handlePopoverDialogKeyDown(
      { key: "Tab", shiftKey: false, preventDefault: () => (prevented = true) },
      dialogContainer,
      clearBtn,
      () => {
        throw new Error("should not close on Tab");
      }
    ),
    "trapped"
  );
  assert.equal(prevented, true);
  assert.equal(closeBtn.focusedCount, 2);

  // Shift+Tab on first control wraps to last enabled control
  prevented = false;
  assert.equal(
    handlePopoverDialogKeyDown(
      { key: "Tab", shiftKey: true, preventDefault: () => (prevented = true) },
      dialogContainer,
      closeBtn,
      () => {
        throw new Error("should not close on Shift+Tab");
      }
    ),
    "trapped"
  );
  assert.equal(prevented, true);
  assert.equal(clearBtn.focusedCount, 1);

  // Escape closes, prevents default, stops propagation, and caller restores focus to trigger
  let closed = false;
  let stopped = false;
  prevented = false;
  assert.equal(
    handlePopoverDialogKeyDown(
      {
        key: "Escape",
        preventDefault: () => (prevented = true),
        stopPropagation: () => (stopped = true),
      },
      dialogContainer,
      lightBtn,
      () => {
        closed = true;
        restoreDialogTriggerFocus(triggerBtn);
      }
    ),
    "closed"
  );
  assert.equal(closed, true);
  assert.equal(prevented, true);
  assert.equal(stopped, true);
  assert.equal(triggerBtn.focusedCount, 1);

  // Outside click helper distinguishes dialog, trigger, and outside elements
  const outsideNode = {};
  const triggerWrap = { contains: (n) => n === triggerBtn };
  assert.equal(isOutsidePopoverTarget(lightBtn, dialogContainer, triggerWrap), false);
  assert.equal(isOutsidePopoverTarget(triggerBtn, dialogContainer, triggerWrap), false);
  assert.equal(isOutsidePopoverTarget(outsideNode, dialogContainer, triggerWrap), true);

  // Disconnected trigger does not throw or focus stale node
  const detachedTrigger = makeFocusableButton("detached", { isConnected: false });
  assert.equal(restoreDialogTriggerFocus(detachedTrigger), false);
  assert.equal(detachedTrigger.focusedCount, 0);
});

test("SourceDrawer renders keyboard-accessible receipt highlights with meaningful roles, labels, and pressed state", async () => {
  const { SourceDrawer } = await loadBundledComponent("src/components/SourceDrawer.tsx");
  const report = makeSourceReport();

  const htmlInactive = renderToStaticMarkup(
    React.createElement(SourceDrawer, {
      report,
      selectedSourceId: "S1",
      selectedClaimId: null,
      onSelect: () => {},
    })
  );

  // Verified and unverified marks both expose role="button", tabIndex="0", aria-pressed, and descriptive aria-label
  assert.match(
    htmlInactive,
    /<mark[^>]*data-claim-id="C1"[^>]*role="button"[^>]*tabIndex="0"[^>]*aria-pressed="false"[^>]*aria-label="Verified quote:/i
  );
  assert.match(
    htmlInactive,
    /<mark[^>]*data-claim-id="C2"[^>]*role="button"[^>]*tabIndex="0"[^>]*aria-pressed="false"[^>]*aria-label="Unverified passage:/i
  );

  // Accessible alternative claim list buttons remain intact and carry data-claim-id for focus fallback
  assert.match(htmlInactive, /Key points from this source/);
  assert.match(htmlInactive, /<button[^>]*data-claim-id="C1"[^>]*aria-pressed="false"/);
  assert.match(htmlInactive, /<button[^>]*data-claim-id="C2"[^>]*aria-pressed="false"/);
  assert.match(htmlInactive, /Prototypes achieved 400 Wh\/kg in laboratory tests\./);
  // Source title heading is programmatically focusable as fallback when no receipt exists
  assert.match(htmlInactive, /<h2[^>]*tabIndex="-1"[^>]*>Battery Benchmark Study<\/h2>/i);

  // Active selection synchronizes aria-pressed="true" and is-active class on the receipt mark
  const htmlActive = renderToStaticMarkup(
    React.createElement(SourceDrawer, {
      report,
      selectedSourceId: "S1",
      selectedClaimId: "C1",
      onSelect: () => {},
    })
  );
  assert.match(
    htmlActive,
    /<mark[^>]*data-claim-id="C1"[^>]*role="button"[^>]*tabIndex="0"[^>]*aria-pressed="true"[^>]*class="quote-mark\s+is-active"/i
  );
  assert.match(
    htmlActive,
    /<mark[^>]*data-claim-id="C2"[^>]*role="button"[^>]*tabIndex="0"[^>]*aria-pressed="false"/i
  );
});

test("AppHeader keeps closed settings completely absent/non-interactive and exposes dialog semantics on trigger", async () => {
  const { AppHeader } = await loadBundledComponent("src/components/AppHeader.tsx");
  const html = renderToStaticMarkup(
    React.createElement(AppHeader, {
      route: { name: "home" },
      historyCount: 2,
      themePref: "system",
      onThemePref: () => {},
      accent: "blue",
      onAccent: () => {},
      health: {
        status: "ok",
        configured_llm_providers: ["gemini"],
        tavily_enabled: false,
        pdf_support: true,
        saved_runs_count: 2,
        cache_stats: {
          search_entries: 4,
          page_entries: 5,
          ttl_hours: 24,
          total_calls_saved: 9,
        },
        depth_budgets: { quick: 5, standard: 10, deep: 14 },
      },
      healthError: false,
      onClearCache: async () => {},
    })
  );

  // Trigger exposes proper disclosure/dialog semantics when closed
  assert.match(html, /aria-expanded="false"[^>]*aria-haspopup="dialog"[^>]*aria-label="Settings"/);
  assert.doesNotMatch(html, /aria-controls="settings-menu"/);

  // Closed settings dialog and its interactive buttons must not exist in DOM when closed
  assert.doesNotMatch(html, /id="settings-menu"/);
  assert.doesNotMatch(html, /Clear saved results/);
  assert.doesNotMatch(html, /Blue accent/);
});

test("CitedMarkdown keeps stable default sectionClaimIds and stable anchor component identity across rerenders", async () => {
  const { CitedMarkdown, EMPTY_CLAIM_IDS } = await loadBundledComponent("src/components/CitedMarkdown.tsx");
  assert.ok(Array.isArray(EMPTY_CLAIM_IDS));
  assert.equal(EMPTY_CLAIM_IDS.length, 0);

  const report = makeSourceReport();

  // Render CitedMarkdown cleanly when sectionClaimIds is omitted (e.g. Executive Summary)
  const html = renderToStaticMarkup(
    React.createElement(CitedMarkdown, {
      text: "Verified finding [S1].",
      report,
      blockKey: "summary",
      onOpenSource: () => {},
    })
  );
  assert.match(html, /class="cite-chip\s*"/);
  assert.match(html, /aria-haspopup="dialog"/);

  // Verify with a stateful React hook dispatcher that consecutive rerenders (e.g. when async
  // metadata finishes loading in App) preserve the exact ReactMarkdown `components.a` function
  // identity so an open CitationChip dialog never unmounts or loses focus.
  const internals = React.__SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED;
  const prevDispatcher = internals.ReactCurrentDispatcher.current;
  const hookSlots = [];
  let hookIdx = 0;

  const testDispatcher = {
    useRef(initialValue) {
      const idx = hookIdx++;
      if (!(idx in hookSlots)) hookSlots[idx] = { current: initialValue };
      return hookSlots[idx];
    },
    useMemo(factory, deps) {
      const idx = hookIdx++;
      const prev = hookSlots[idx];
      const sameDeps =
        prev &&
        deps &&
        prev.deps &&
        deps.length === prev.deps.length &&
        deps.every((d, i) => Object.is(d, prev.deps[i]));
      if (sameDeps) return prev.value;
      const value = factory();
      hookSlots[idx] = { value, deps };
      return value;
    },
  };

  try {
    internals.ReactCurrentDispatcher.current = testDispatcher;

    // Render 1: metadata still loading, sectionClaimIds omitted
    hookIdx = 0;
    const tree1 = CitedMarkdown({
      text: "Verified finding [S1].",
      report,
      blockKey: "summary",
      onOpenSource: () => {},
    });
    const components1 = tree1.props.children.props.components;

    // Render 2: metadata finished loading (parent rerender, new onOpenSource ref, omitted sectionClaimIds)
    hookIdx = 0;
    const tree2 = CitedMarkdown({
      text: "Verified finding [S1].",
      report,
      blockKey: "summary",
      onOpenSource: () => {},
    });
    const components2 = tree2.props.children.props.components;

    assert.equal(components1, components2, "ReactMarkdown components object must stay stable across rerenders");
    assert.equal(components1.a, components2.a, "Anchor component identity must stay stable so CitationChip never remounts");
  } finally {
    internals.ReactCurrentDispatcher.current = prevDispatcher;
  }
});

test("focusSourceReceiptTarget focuses receipt first, then claim button, heading, and fallback control", () => {
  const makeScrollableTarget = (label, connected = true) => ({
    label,
    isConnected: connected,
    focusedCount: 0,
    lastFocusOptions: null,
    scrollCalls: [],
    focus(options) {
      this.focusedCount += 1;
      this.lastFocusOptions = options ?? null;
    },
    scrollIntoView(options) {
      this.scrollCalls.push(options);
    },
  });

  const receiptMark = makeScrollableTarget("receipt-C1");
  const claimBtn = makeScrollableTarget("claim-C1");
  const heading = makeScrollableTarget("source-heading");
  const backBtn = makeScrollableTarget("all-sources");

  // 1. Receipt highlight exists -> focuses the highlighted receipt directly
  const res1 = focusSourceReceiptTarget({
    textContainer: { querySelector: (sel) => (sel === 'mark[data-claim-id="C1"]' ? receiptMark : null) },
    claimListContainer: { querySelector: (sel) => (sel === 'button[data-claim-id="C1"]' ? claimBtn : null) },
    heading,
    fallbackControl: backBtn,
    claimId: "C1",
  });
  assert.equal(res1, "receipt");
  assert.equal(receiptMark.focusedCount, 1);
  assert.deepEqual(receiptMark.lastFocusOptions, { preventScroll: true });
  assert.deepEqual(receiptMark.scrollCalls, [{ behavior: "smooth", block: "center" }]);
  assert.equal(claimBtn.focusedCount, 0);

  // 2. Receipt highlight missing (unverified quote not in text) -> falls back to matching claim button
  const res2 = focusSourceReceiptTarget({
    textContainer: { querySelector: () => null },
    claimListContainer: { querySelector: (sel) => (sel === 'button[data-claim-id="C2"]' ? claimBtn : null) },
    heading,
    fallbackControl: backBtn,
    claimId: "C2",
  });
  assert.equal(res2, "claim");
  assert.equal(claimBtn.focusedCount, 1);

  // 3. No claim selected -> falls back to source heading
  const res3 = focusSourceReceiptTarget({
    textContainer: { querySelector: () => null },
    claimListContainer: { querySelector: () => null },
    heading,
    fallbackControl: backBtn,
    claimId: null,
  });
  assert.equal(res3, "heading");
  assert.equal(heading.focusedCount, 1);

  // 4. Disconnected heading -> falls back to All sources control
  const detachedHeading = makeScrollableTarget("detached-heading", false);
  const res4 = focusSourceReceiptTarget({
    textContainer: { querySelector: () => null },
    claimListContainer: { querySelector: () => null },
    heading: detachedHeading,
    fallbackControl: backBtn,
    claimId: null,
  });
  assert.equal(res4, "fallback");
  assert.equal(detachedHeading.focusedCount, 0);
  assert.equal(backBtn.focusedCount, 1);

  // 5. Nothing available -> safe no-op
  assert.equal(focusSourceReceiptTarget({ claimId: "C1" }), "none");
});

test("CSS, components, and packaged static bundle enforce focus visibility, short-viewport settings scroll, and focus handoff", () => {
  const css = fs.readFileSync(path.join(webDir, "src/index.css"), "utf8");
  const activeIdx = css.indexOf("mark.quote-mark.is-active");
  const focusIdx = css.indexOf("mark.quote-mark:focus-visible");
  assert.ok(activeIdx !== -1 && focusIdx > activeIdx, "mark.quote-mark:focus-visible must appear after .is-active");
  assert.match(css, /mark\.quote-mark:focus-visible\s*\{[^}]*outline:\s*2px solid var\(--accent\);/);
  assert.match(
    css,
    /\.settings-popover\s*\{[^}]*max-height:\s*calc\(100dvh - var\(--header-h\) - 24px\);[^}]*overflow-y:\s*auto;/
  );
  assert.doesNotMatch(css, /\.popover-menu\s*\{/);
  assert.match(css, /\.collapse-grid\s*\{[^}]*visibility:\s*hidden;\s*pointer-events:\s*none;/);
  assert.match(css, /\.collapse-grid\.is-open\s*\{[^}]*visibility:\s*visible;\s*pointer-events:\s*auto;/);

  const headerSrc = fs.readFileSync(path.join(webDir, "src/components/AppHeader.tsx"), "utf8");
  assert.match(headerSrc, /focusOpenedDialog\(/);
  assert.match(headerSrc, /handlePopoverDialogKeyDown\(/);
  assert.match(headerSrc, /restoreDialogTriggerFocus\(/);
  assert.match(headerSrc, /addEventListener\("keydown",\s*onKeyDown,\s*true\)/);

  const drawerSrc = fs.readFileSync(path.join(webDir, "src/components/SourceDrawer.tsx"), "utf8");
  assert.match(drawerSrc, /handleReceiptHighlightKeyDown\(/);
  assert.match(drawerSrc, /buildReceiptHighlightLabel\(/);
  assert.match(drawerSrc, /nextReceiptSelection\(/);
  assert.match(drawerSrc, /focusSourceReceiptTarget\(/);

  const chipSrc = fs.readFileSync(path.join(webDir, "src/components/CitationChip.tsx"), "utf8");
  assert.match(chipSrc, /close\(false\);\s*onOpenSource\(/);

  const reportViewerSrc = fs.readFileSync(path.join(webDir, "src/components/ReportViewer.tsx"), "utf8");
  assert.match(reportViewerSrc, /disabled=\{!focusable\}/);

  const appSrc = fs.readFileSync(path.join(webDir, "src/App.tsx"), "utf8");
  assert.match(appSrc, /querySelector\('\[role="dialog"\]:not\(\[aria-hidden="true"\]\):not\(\[hidden\]\)'\)/);
  assert.match(appSrc, /focusRequestKey=\{selection\.focusNonce\}/);
  assert.match(appSrc, /onFocusHandled=\{handleSourceFocusHandled\}/);

  // Packaged static CSS & JS bundles include the updated focus styles, short-viewport settings scroll, and keyboard handlers
  const assetsDir = path.join(repoDir, "src", "evidentia", "api", "static", "assets");
  const cssFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".css"));
  const jsFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".js"));
  const builtCss = cssFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");
  const builtJs = jsFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");

  assert.match(builtCss, /mark\.quote-mark:focus-visible/);
  assert.match(builtCss, /\.settings-popover\{[^}]*max-height:calc\(100dvh - var\(--header-h\) - 24px\)[^}]*overflow-y:auto/);
  assert.match(builtJs, /Close settings/);
  assert.match(builtJs, /Verified quote/);
  assert.match(builtJs, /Unverified passage/);
});
