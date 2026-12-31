#!/usr/bin/env node
/**
 * Integrated offline Chromium regression suite for the packaged Evidentia workbench.
 *
 * Drives real headless Chromium over Chrome DevTools Protocol (CDP) using Node's
 * built-in `WebSocket` and `fetch` (zero external npm dependencies) against
 * `scripts/mock_workbench_server.py` (loopback-only, zero API keys, zero live calls).
 *
 * Fails closed with exit code 2 (`BLOCKED: ...`) if no Chromium binary is available —
 * never skips assertions or fabricates a green release gate.
 */

import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WEB_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(WEB_DIR, "..");

function findExecutableOnPath(cmd) {
  const probe = spawnSync("which", [cmd], { encoding: "utf8" });
  if (probe.status === 0) {
    const resolved = probe.stdout.trim().split("\n")[0];
    if (resolved && fs.existsSync(resolved)) return resolved;
  }
  return null;
}

function findChromiumBinary() {
  const envPath = process.env.EVIDENTIA_CHROMIUM_PATH?.trim();
  if (envPath) {
    if (fs.existsSync(envPath)) return envPath;
    throw new Error(`BLOCKED: EVIDENTIA_CHROMIUM_PATH does not exist: ${envPath}`);
  }

  for (const candidate of [
    "chromium",
    "chromium-browser",
    "google-chrome",
    "google-chrome-stable",
  ]) {
    const found = findExecutableOnPath(candidate);
    if (found) return found;
  }

  const playwrightRoots = [
    process.env.PLAYWRIGHT_BROWSERS_PATH,
    path.join(os.homedir(), ".cache", "ms-playwright"),
  ].filter(Boolean);

  for (const root of playwrightRoots) {
    if (!fs.existsSync(root)) continue;
    const entries = fs.readdirSync(root).sort().reverse();
    for (const entry of entries) {
      if (entry.startsWith("chromium-")) {
        const bin = path.join(root, entry, "chrome-linux64", "chrome");
        if (fs.existsSync(bin)) return bin;
      }
    }
    for (const entry of entries) {
      if (entry.startsWith("chromium_headless_shell-")) {
        const bin = path.join(
          root,
          entry,
          "chrome-headless-shell-linux64",
          "chrome-headless-shell"
        );
        if (fs.existsSync(bin)) return bin;
      }
    }
  }

  return null;
}

function findPythonBinary() {
  const envPy = process.env.EVIDENTIA_PYTHON?.trim();
  if (envPy && fs.existsSync(envPy)) return envPy;

  const venvPy = path.join(REPO_ROOT, ".venv", "bin", "python");
  if (fs.existsSync(venvPy)) return venvPy;

  const sysPy = findExecutableOnPath("python3") || findExecutableOnPath("python");
  if (sysPy) return sysPy;
  throw new Error("BLOCKED: No Python executable found to start mock_workbench_server.py");
}

async function startMockServer(pythonBin) {
  const scriptPath = path.join(REPO_ROOT, "scripts", "mock_workbench_server.py");
  const proc = spawn(pythonBin, [scriptPath, "--host", "127.0.0.1", "--port", "0"], {
    cwd: REPO_ROOT,
    stdio: ["ignore", "pipe", "pipe"],
  });

  let stderr = "";
  proc.stderr.on("data", (chunk) => {
    stderr += chunk.toString();
  });

  const baseUrl = await new Promise((resolve, reject) => {
    let stdoutBuf = "";
    const timer = setTimeout(() => {
      reject(new Error(`Mock workbench server timed out.\nstderr:\n${stderr}`));
    }, 15_000);

    proc.stdout.on("data", (chunk) => {
      stdoutBuf += chunk.toString();
      const match = stdoutBuf.match(/READY (http:\/\/127\.0\.0\.1:\d+)/);
      if (match) {
        clearTimeout(timer);
        resolve(match[1]);
      }
    });
    proc.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`Mock workbench server exited early (${code}).\nstderr:\n${stderr}`));
    });
  });

  return {
    baseUrl,
    async stop() {
      if (proc.exitCode === null) {
        proc.kill("SIGTERM");
        await new Promise((resolve) => {
          const t = setTimeout(() => {
            if (proc.exitCode === null) proc.kill("SIGKILL");
            resolve();
          }, 3000);
          proc.once("exit", () => {
            clearTimeout(t);
            resolve();
          });
        });
      }
    },
  };
}

async function launchChromium(chromeBin) {
  const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), "evidentia-cdp-"));
  const cfgDir = path.join(tempRoot, "cfg");
  const cacheDir = path.join(tempRoot, "cache");
  const dataDir = path.join(tempRoot, "data");
  const profileDir = path.join(tempRoot, "profile");
  for (const d of [cfgDir, cacheDir, dataDir, profileDir]) {
    fs.mkdirSync(d, { recursive: true });
  }

  const args = [
    "--headless=new",
    "--no-sandbox",
    "--disable-gpu",
    "--disable-dev-shm-usage",
    "--disable-crash-reporter",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-networking",
    "--disable-component-update",
    "--disable-sync",
    `--user-data-dir=${profileDir}`,
    "--remote-debugging-address=127.0.0.1",
    "--remote-debugging-port=0",
    "about:blank",
  ];

  const proc = spawn(chromeBin, args, {
    stdio: ["ignore", "pipe", "pipe"],
    env: {
      ...process.env,
      XDG_CONFIG_HOME: cfgDir,
      XDG_CACHE_HOME: cacheDir,
      XDG_DATA_HOME: dataDir,
    },
  });

  let stderr = "";
  const devToolsUrl = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(`Chromium CDP failed to start within 15s.\nstderr:\n${stderr}`));
    }, 15_000);

    proc.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
      const match = stderr.match(/DevTools listening on (ws:\/\/127\.0\.0\.1:\d+\/devtools\/browser\/\S+)/);
      if (match) {
        clearTimeout(timer);
        resolve(match[1]);
      }
    });
    proc.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`Chromium exited early (${code}).\nstderr:\n${stderr}`));
    });
  });

  const debugPort = new URL(devToolsUrl).port;
  const targetsRes = await fetch(`http://127.0.0.1:${debugPort}/json/list`);
  const targets = await targetsRes.json();
  const pageTarget = targets.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
  if (!pageTarget) {
    throw new Error(`No inspectable page target found from Chromium (${JSON.stringify(targets)})`);
  }

  const cdp = await CdpClient.connect(pageTarget.webSocketDebuggerUrl);
  return {
    cdp,
    async close() {
      try {
        await cdp.close();
      } catch {
        // ignore close errors during teardown
      }
      if (proc.exitCode === null) {
        proc.kill("SIGTERM");
        await new Promise((resolve) => {
          const t = setTimeout(() => {
            if (proc.exitCode === null) proc.kill("SIGKILL");
            resolve();
          }, 3000);
          proc.once("exit", () => {
            clearTimeout(t);
            resolve();
          });
        });
      }
      fs.rmSync(tempRoot, { recursive: true, force: true });
    },
  };
}

class CdpClient {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
    this.consoleErrors = [];
    this.pageExceptions = [];
    this.cspViolations = [];
    this.mainDocumentStatuses = new Map();

    ws.addEventListener("message", (event) => {
      const msg = JSON.parse(typeof event.data === "string" ? event.data : event.data.toString());
      if (msg.id) {
        const entry = this.pending.get(msg.id);
        if (entry) {
          this.pending.delete(msg.id);
          if (msg.error) {
            entry.reject(new Error(`CDP ${entry.method} failed: ${msg.error.message}`));
          } else {
            entry.resolve(msg.result);
          }
        }
        return;
      }

      if (msg.method === "Runtime.exceptionThrown") {
        const detail = msg.params?.exceptionDetails;
        const text =
          detail?.exception?.description ||
          detail?.text ||
          JSON.stringify(detail);
        this.pageExceptions.push(text);
      } else if (msg.method === "Runtime.consoleAPICalled") {
        if (msg.params?.type === "error") {
          const args = (msg.params.args || []).map((a) => a.value ?? a.description ?? "").join(" ");
          this.consoleErrors.push(args);
        }
      } else if (msg.method === "Network.responseReceived") {
        if (msg.params?.type === "Document") {
          this.mainDocumentStatuses.set(
            msg.params.response.url,
            msg.params.response.status
          );
        }
      } else if (msg.method === "Runtime.bindingCalled" && msg.params?.name === "__reportCspViolation") {
        this.cspViolations.push(msg.params.payload);
      }

      const handlers = this.listeners.get(msg.method);
      if (handlers) {
        for (const fn of [...handlers]) fn(msg.params);
      }
    });
  }

  static async connect(wsUrl) {
    const ws = new WebSocket(wsUrl);
    await new Promise((resolve, reject) => {
      ws.addEventListener("open", resolve, { once: true });
      ws.addEventListener("error", (err) => reject(new Error(`CDP WS error: ${err.message || err}`)), {
        once: true,
      });
    });
    const client = new CdpClient(ws);
    await client.send("Page.enable");
    await client.send("Runtime.enable");
    await client.send("Network.enable");
    await client.send("DOM.enable");
    await client.send("Runtime.addBinding", { name: "__reportCspViolation" });
    await client.send("Page.addScriptToEvaluateOnNewDocument", {
      source: `
        window.addEventListener('securitypolicyviolation', (e) => {
          try {
            window.__reportCspViolation(JSON.stringify({
              violatedDirective: e.violatedDirective,
              effectiveDirective: e.effectiveDirective,
              blockedURI: e.blockedURI,
              sourceFile: e.sourceFile,
              lineNumber: e.lineNumber
            }));
          } catch {}
        });
      `,
    });
    return client;
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { method, resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  once(method, timeoutMs = 15_000) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        set.delete(wrapper);
        reject(new Error(`Timed out waiting for CDP event ${method}`));
      }, timeoutMs);
      const set = this.listeners.get(method) || new Set();
      this.listeners.set(method, set);
      const wrapper = (params) => {
        clearTimeout(timer);
        set.delete(wrapper);
        resolve(params);
      };
      set.add(wrapper);
    });
  }

  clearErrors() {
    this.consoleErrors = [];
    this.pageExceptions = [];
    this.cspViolations = [];
  }

  assertZeroBrowserErrors(contextLabel) {
    const issues = [];
    if (this.consoleErrors.length) {
      issues.push(`console.error: ${this.consoleErrors.join(" | ")}`);
    }
    if (this.pageExceptions.length) {
      issues.push(`uncaught exceptions: ${this.pageExceptions.join(" | ")}`);
    }
    if (this.cspViolations.length) {
      issues.push(`CSP violations: ${this.cspViolations.join(" | ")}`);
    }
    assert.equal(issues.length, 0, `[${contextLabel}] Unexpected browser errors:\n${issues.join("\n")}`);
  }

  async setViewport(width, height, mobile = false) {
    await this.send("Emulation.setDeviceMetricsOverride", {
      width,
      height,
      deviceScaleFactor: 1,
      mobile,
    });
  }

  async emulateMedia(media) {
    await this.send("Emulation.setEmulatedMedia", { media });
  }

  async goto(url) {
    this.mainDocumentStatuses.delete(url);
    const loadPromise = this.once("Page.loadEventFired", 15_000);
    await this.send("Page.navigate", { url });
    await loadPromise;
    await this.waitFor(
      "document.readyState === 'complete' && Boolean(document.querySelector('#root') && document.querySelector('#root').children.length > 0)",
      { label: `mount ${url}` }
    );
    return this.mainDocumentStatuses.get(url) ?? null;
  }

  async reload() {
    const loadPromise = this.once("Page.loadEventFired", 15_000);
    await this.send("Page.reload", { ignoreCache: false });
    await loadPromise;
    await this.waitFor(
      "document.readyState === 'complete' && Boolean(document.querySelector('#root') && document.querySelector('#root').children.length > 0)",
      { label: "reload mount" }
    );
  }

  async evalJs(expression) {
    const res = await this.send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(
        `evalJs threw: ${res.exceptionDetails.exception?.description || res.exceptionDetails.text}`
      );
    }
    return res.result?.value;
  }

  async waitFor(expression, { timeoutMs = 10_000, label = expression } = {}) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const value = await this.evalJs(`Boolean(${expression})`);
      if (value) return true;
      await sleep(40);
    }
    const diag = await this.evalJs(
      `({ path: location.pathname, title: document.title, h1: document.querySelector('h1')?.textContent?.trim(), textSample: document.body?.innerText?.slice(0, 400) })`
    );
    throw new Error(`Timed out waiting for [${label}] (${timeoutMs}ms). Page state: ${JSON.stringify(diag)}`);
  }

  async pressKey(key, { shift = false } = {}) {
    const keyMap = {
      Tab: { code: "Tab", keyCode: 9 },
      Escape: { code: "Escape", keyCode: 27 },
      Enter: { code: "Enter", keyCode: 13 },
      " ": { code: "Space", keyCode: 32, text: " " },
    };
    const info = keyMap[key] || { code: `Key${key.toUpperCase()}`, keyCode: key.charCodeAt(0) };
    const modifiers = shift ? 8 : 0; // CDP Shift modifier bit = 8
    await this.send("Input.dispatchKeyEvent", {
      type: info.text ? "keyDown" : "rawKeyDown",
      key,
      code: info.code,
      windowsVirtualKeyCode: info.keyCode,
      nativeVirtualKeyCode: info.keyCode,
      modifiers,
      ...(info.text ? { text: info.text, unmodifiedText: info.text } : {}),
    });
    await this.send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key,
      code: info.code,
      windowsVirtualKeyCode: info.keyCode,
      nativeVirtualKeyCode: info.keyCode,
      modifiers,
    });
    await sleep(30);
  }

  async clickButtonByText(text) {
    const clicked = await this.evalJs(`(() => {
      const target = ${JSON.stringify(text)};
      const buttons = [...document.querySelectorAll('button, [role="tab"]')];
      const match = buttons.find((el) => {
        const label = (el.getAttribute('aria-label') || '').trim();
        const content = (el.textContent || '').replace(/\\s+/g, ' ').trim();
        return (label === target || content === target || content.startsWith(target)) && el.offsetParent !== null;
      });
      if (!match) return false;
      match.click();
      return true;
    })()`);
    assert.equal(clicked, true, `Could not find visible button matching ${JSON.stringify(text)}`);
    await sleep(50);
  }

  async close() {
    this.ws.close();
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function runFlow(name, cdp, fn) {
  cdp.clearErrors();
  const started = performance.now();
  await fn();
  cdp.assertZeroBrowserErrors(name);
  const elapsed = Math.round(performance.now() - started);
  console.log(`  PASS  ${name} (${elapsed}ms)`);
}

async function main() {
  let chromeBin;
  try {
    chromeBin = findChromiumBinary();
  } catch (err) {
    console.error(err instanceof Error ? err.message : String(err));
    process.exit(2);
  }
  if (!chromeBin) {
    console.error(
      "BLOCKED: No Chromium/Chrome executable found. Install Chromium or set EVIDENTIA_CHROMIUM_PATH."
    );
    process.exit(2);
  }

  const pythonBin = findPythonBinary();
  console.log(`Browser regression runner`);
  console.log(`  Chromium: ${chromeBin}`);
  console.log(`  Python:   ${pythonBin}`);

  const server = await startMockServer(pythonBin);
  const browser = await launchChromium(chromeBin);
  const { cdp } = browser;
  const baseUrl = server.baseUrl;

  try {
    await cdp.setViewport(1280, 800, false);

    // -----------------------------------------------------------------------
    // Flow 1: Demo report & explicit synthetic fixture provenance + export
    // -----------------------------------------------------------------------
    await runFlow("1. demo flow & synthetic provenance", cdp, async () => {
      const status = await cdp.goto(`${baseUrl}/`);
      assert.equal(status, 200, "Home route should return HTTP 200");
      await cdp.waitFor("document.body.innerText.includes('Open the example report')", {
        label: "home demo button",
      });

      await cdp.clickButtonByText("Open the example report");
      await cdp.waitFor("location.pathname === '/runs/demo_solid_state_2026'", {
        label: "demo report route",
      });
      await cdp.waitFor("document.body.innerText.includes('Synthetic example fixture')", {
        label: "synthetic fixture banner",
      });

      const demoState = await cdp.evalJs(`(() => {
        const text = document.body.innerText;
        return {
          hasBanner: text.includes('Synthetic example fixture'),
          hasVersion: text.includes('demo.2026.06.v1'),
          hasSnapshotDate: text.includes('Snapshot as of'),
          chipCount: document.querySelectorAll('button.cite-chip').length,
        };
      })()`);
      assert.equal(demoState.hasBanner, true, "Demo provenance banner missing");
      assert.equal(demoState.hasVersion, true, "Demo fixture version missing");
      assert.equal(demoState.hasSnapshotDate, true, "Demo snapshot date missing");
      assert.ok(demoState.chipCount >= 3, "Expected citation chips in demo report");

      // Open citation chip and verify verbatim receipt popover, then close with Escape
      await cdp.evalJs("document.querySelector('button.cite-chip').click()");
      await cdp.waitFor("Boolean(document.querySelector('.cite-popover'))", {
        label: "demo citation popover",
      });
      const popText = await cdp.evalJs("document.querySelector('.cite-popover').innerText");
      assert.ok(popText.includes("Quote confirmed (full text)"), "Demo quote confirmation badge missing");
      await cdp.pressKey("Escape");
      await cdp.waitFor("!document.querySelector('.cite-popover')", {
        label: "demo citation popover closed",
      });

      // Intercept Blob creation when clicking Markdown export to confirm provenance disclosure
      const exportedMd = await cdp.evalJs(`(async () => {
        let capturedBlob = null;
        const origCreate = URL.createObjectURL;
        URL.createObjectURL = (blob) => {
          capturedBlob = blob;
          return 'blob:offline-intercepted';
        };
        try {
          const btn = [...document.querySelectorAll('button')].find(
            (b) => b.textContent && b.textContent.trim() === 'Markdown'
          );
          btn.click();
          return capturedBlob ? await capturedBlob.text() : '';
        } finally {
          URL.createObjectURL = origCreate;
        }
      })()`);
      assert.ok(exportedMd.includes("Example Fixture"), "Demo Markdown export missing fixture disclosure");
      assert.ok(exportedMd.includes("demo.2026.06.v1"), "Demo Markdown export missing fixture version");
    });

    // -----------------------------------------------------------------------
    // Flow 2: Start research, SSE reload/reconnect, ?from= cursor & completion
    // -----------------------------------------------------------------------
    await runFlow("2. start / SSE reconnect / atomic conflict snapshot", cdp, async () => {
      await cdp.goto(`${baseUrl}/`);
      await cdp.waitFor("Boolean(document.querySelector('form[role=\"search\"] input[type=\"text\"]'))", {
        label: "hero research input",
      });

      // Fill React-controlled input and submit
      await cdp.evalJs(`(() => {
        const input = document.querySelector('form[role="search"] input[type="text"]');
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
        setter.call(input, 'SSE_RECONNECT_TEST: Resumable streaming verification');
        input.dispatchEvent(new Event('input', { bubbles: true }));
      })()`);
      await sleep(30);
      await cdp.evalJs(`document.querySelector('form[role="search"] button[type="submit"]').click()`);

      await cdp.waitFor("location.pathname.startsWith('/runs/run_')", {
        label: "live run route",
      });
      await cdp.waitFor(
        "document.body.innerText.includes('Initial synthetic conflict K1') && document.body.innerText.includes('Initial synthetic conflict K2')",
        { label: "initial 2 conflicts rendered" }
      );

      const liveRunId = await cdp.evalJs("location.pathname.replace('/runs/', '')");
      const beforeReload = await cdp.evalJs(`(() => {
        const dds = [...document.querySelectorAll('dl div')].map((el) => [
          el.querySelector('dt')?.textContent?.trim(),
          el.querySelector('dd')?.textContent?.trim(),
        ]);
        return Object.fromEntries(dds);
      })()`);
      assert.equal(beforeReload["Searches"], "2", "Searches counter before reload");
      assert.equal(beforeReload["Disagreements"], "2", "Disagreements counter before reload");

      // Verify explicit ?from=4 cursor skips earlier events 0..3 and resumes strictly at id: 4
      const cursorCheck = await cdp.evalJs(`(async () => {
        const ctrl = new AbortController();
        const res = await fetch('/api/research/${liveRunId}/stream?from=4', { signal: ctrl.signal });
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = '';
        while (!buf.includes('id: 4')) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
        }
        ctrl.abort();
        return buf;
      })()`);
      assert.ok(cursorCheck.includes("id: 4"), "Expected SSE ?from=4 to emit id: 4");
      assert.equal(cursorCheck.includes("id: 0"), false, "SSE ?from=4 must not replay id: 0");
      assert.equal(cursorCheck.includes("id: 3"), false, "SSE ?from=4 must not replay id: 3");

      // Full page reload mid-run to verify real browser reconnection & no duplicate steps
      await cdp.reload();
      await cdp.waitFor(
        "document.body.innerText.includes('Initial synthetic conflict K1') && document.body.innerText.includes('Researching')",
        { label: "reconnected live progress after reload" }
      );
      const afterReload = await cdp.evalJs(`(() => {
        const dds = [...document.querySelectorAll('dl div')].map((el) => [
          el.querySelector('dt')?.textContent?.trim(),
          el.querySelector('dd')?.textContent?.trim(),
        ]);
        const stepsBtn = [...document.querySelectorAll('[role="tab"]')].find((el) =>
          el.textContent?.includes('Steps')
        );
        return {
          counters: Object.fromEntries(dds),
          stepsTabText: stepsBtn?.textContent?.replace(/\\s+/g, ' ').trim(),
        };
      })()`);
      assert.equal(afterReload.counters["Searches"], "2", "Searches counter preserved after reload");
      assert.equal(afterReload.counters["Disagreements"], "2", "Disagreements counter preserved after reload");
      assert.equal(
        afterReload.stepsTabText.replace(/\s+/g, ""),
        "Steps2",
        "Steps must not duplicate on reload"
      );

      // Release server continuation gate -> verify atomic [K1,K2]->[K3] replacement live
      const releaseRes = await fetch(`${baseUrl}/api/test-control/continue/${liveRunId}`, {
        method: "POST",
      });
      assert.equal(releaseRes.status, 200);

      await cdp.waitFor(
        "document.body.innerText.includes('Final reconciled disagreement K3') && !document.body.innerText.includes('Initial synthetic conflict K1') && !document.body.innerText.includes('Initial synthetic conflict K2')",
        { label: "atomic conflict replacement [K1,K2]->[K3]" }
      );
      const afterArbitration = await cdp.evalJs(`(() => {
        const dds = [...document.querySelectorAll('dl div')].map((el) => [
          el.querySelector('dt')?.textContent?.trim(),
          el.querySelector('dd')?.textContent?.trim(),
        ]);
        const stepsBtn = [...document.querySelectorAll('[role="tab"]')].find((el) =>
          el.textContent?.includes('Steps')
        );
        return {
          counters: Object.fromEntries(dds),
          stepsTabText: (stepsBtn?.textContent || '').replace(/\\s+/g, ''),
        };
      })()`);
      assert.equal(afterArbitration.counters["Disagreements"], "1", "Disagreements must drop atomically to 1");
      assert.equal(afterArbitration.stepsTabText, "Steps3", "Steps must advance monotonically to 3");

      // Release final gate -> run completes and loads saved report automatically
      const finishRes = await fetch(`${baseUrl}/api/test-control/finish/${liveRunId}`, {
        method: "POST",
      });
      assert.equal(finishRes.status, 200);

      await cdp.waitFor("document.body.innerText.includes('Resumable Stream Findings')", {
        label: "completed live report rendered",
      });
    });

    // -----------------------------------------------------------------------
    // Flow 3: Start research & cooperative cancellation (no ghost report)
    // -----------------------------------------------------------------------
    await runFlow("3. start / cooperative cancel (zero ghost report)", cdp, async () => {
      await cdp.goto(`${baseUrl}/`);
      await cdp.evalJs(`(() => {
        const input = document.querySelector('form[role="search"] input[type="text"]');
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
        setter.call(input, 'CANCEL_COOP_TEST: Cooperative cancellation check');
        input.dispatchEvent(new Event('input', { bubbles: true }));
      })()`);
      await sleep(30);
      await cdp.evalJs(`document.querySelector('form[role="search"] button[type="submit"]').click()`);

      await cdp.waitFor("document.body.innerText.includes('Stop research')", {
        label: "Stop research button visible",
      });
      const cancelledRunId = await cdp.evalJs("location.pathname.replace('/runs/', '')");
      await cdp.clickButtonByText("Stop research");

      await cdp.waitFor(
        "document.body.innerText.includes('Cancelled') && document.body.innerText.includes('No report was saved')",
        { label: "terminal cancelled state & usage disclosure" }
      );
      const cancelBody = await cdp.evalJs("document.body.innerText");
      assert.ok(
        cancelBody.includes("still count toward usage"),
        "Usage disclosure missing after cancellation"
      );

      // Confirm zero ghost report in SQLite / History
      const runsRes = await fetch(`${baseUrl}/api/runs`);
      const runs = await runsRes.json();
      assert.equal(
        runs.some((r) => r.run_id === cancelledRunId || r.topic.includes("CANCEL_COOP_TEST")),
        false,
        "Cancelled run must never leave a ghost report in SQLite"
      );
    });

    // -----------------------------------------------------------------------
    // Flow 4: Navigation, Unicode history search, Quality view & 404 contracts
    // -----------------------------------------------------------------------
    await runFlow("4. navigation, Unicode history search, quality & 404 boundaries", cdp, async () => {
      await cdp.goto(`${baseUrl}/history`);
      await cdp.waitFor(
        "document.body.innerText.includes('ÉNERGIE Ångström secondary storage benchmark')",
        { label: "history seeded runs loaded" }
      );

      // Unicode case-insensitive search
      await cdp.evalJs(`(() => {
        const input = document.querySelector('input[type="search"], input[placeholder*="Search" i]');
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
        setter.call(input, 'énergie');
        input.dispatchEvent(new Event('input', { bubbles: true }));
      })()`);
      await cdp.waitFor(
        "document.body.innerText.includes('ÉNERGIE Ångström') && !document.body.innerText.includes('Wide table, conflict wrapping')",
        { label: "Unicode history filter match" }
      );

      // Quality route
      await cdp.goto(`${baseUrl}/quality`);
      await cdp.waitFor("document.querySelector('#quality-title')?.textContent?.includes('Quality checks')", {
        label: "quality checks view",
      });
      await cdp.waitFor("Number(document.querySelector('#eval-count')?.value) >= 1", {
        label: "quality benchmark count loaded",
      });
      const evalCountVal = await cdp.evalJs("document.querySelector('#eval-count')?.value");
      assert.ok(Number(evalCountVal) >= 1, "Quality eval count selector should have a valid default");

      // Unknown SPA route must return true HTTP 404 + SPA not-found shell + working action
      const notFoundStatus = await cdp.goto(`${baseUrl}/unknown-route-check`);
      assert.equal(notFoundStatus, 404, "Unknown SPA route must return HTTP 404");
      const notFoundState = await cdp.evalJs(`({
        title: document.title,
        text: document.body.innerText,
      })`);
      assert.equal(notFoundState.title, "Page not found · Evidentia");
      assert.ok(notFoundState.text.includes("Page not found"), "SPA not-found UI missing");

      // Unknown API route must return JSON 404 (never HTML SPA fallback)
      const api404 = await cdp.evalJs(`(async () => {
        const res = await fetch('/api/unknown-endpoint-check');
        return { status: res.status, ct: res.headers.get('content-type') || '' };
      })()`);
      assert.equal(api404.status, 404);
      assert.ok(api404.ct.includes("application/json"), "API 404 must be JSON");
    });

    // -----------------------------------------------------------------------
    // Flow 5: Evidence Map theme/accent live update, Fullscreen portal, isolation
    // -----------------------------------------------------------------------
    await runFlow("5. Evidence Map theme/accent, fullscreen portal & per-report isolation", cdp, async () => {
      await cdp.setViewport(1280, 800, false);
      await cdp.goto(`${baseUrl}/runs/run_wide_gate_01`);
      await cdp.waitFor("document.querySelector('#report-title')?.textContent?.includes('Wide table')", {
        label: "wide report loaded",
      });

      // Open section disclosure on report 1 so we can verify reset on report switch later
      await cdp.evalJs(`(() => {
        const btn = [...document.querySelectorAll('button')].find((b) =>
          b.textContent?.includes('Sources used here')
        );
        btn.click();
      })()`);
      await cdp.waitFor(
        "[...document.querySelectorAll('button')].find((b) => b.textContent?.includes('Sources used here'))?.getAttribute('aria-expanded') === 'true'",
        { label: "section disclosure opened on report 1" }
      );

      // Switch side panel to Map
      await cdp.clickButtonByText("Map");
      await cdp.waitFor("document.querySelectorAll('.react-flow__node').length >= 3", {
        label: "react flow claim nodes rendered",
      });

      const lightNodeBg = await cdp.evalJs(
        "getComputedStyle(document.querySelector('.react-flow__node')).backgroundColor"
      );

      // Switch Theme to Dark and Accent to Forest via Settings -> verify live map update
      await cdp.clickButtonByText("Settings");
      await cdp.waitFor("Boolean(document.getElementById('settings-menu'))", {
        label: "settings opened for theme switch",
      });
      await cdp.clickButtonByText("Dark");
      await cdp.evalJs(`document.querySelector('button[aria-label="Plum accent"]')?.click()`);
      await cdp.pressKey("Escape");
      await sleep(80);

      const darkState = await cdp.evalJs(`({
        theme: document.documentElement.getAttribute('data-theme'),
        accent: document.documentElement.getAttribute('data-accent'),
        nodeBg: getComputedStyle(document.querySelector('.react-flow__node')).backgroundColor,
      })`);
      assert.equal(darkState.theme, "dark");
      assert.equal(darkState.accent, "plum");
      assert.notEqual(
        darkState.nodeBg,
        lightNodeBg,
        "Evidence Map node background should update live on theme switch"
      );

      // Open Fullscreen Map -> verify portal under body, scroll lock, focus inside, Escape return
      await cdp.clickButtonByText("Full screen");
      await cdp.waitFor("Boolean(document.querySelector('.evidence-map-fullscreen'))", {
        label: "fullscreen evidence map dialog",
      });
      const fsState = await cdp.evalJs(`(() => {
        const dlg = document.querySelector('.evidence-map-fullscreen');
        return {
          parentIsBody: dlg?.parentElement === document.body,
          role: dlg?.getAttribute('role'),
          modal: dlg?.getAttribute('aria-modal'),
          bodyOverflow: document.body.style.overflow,
          activeAria: document.activeElement?.getAttribute('aria-label'),
        };
      })()`);
      assert.equal(fsState.parentIsBody, true, "Fullscreen dialog must portal to document.body");
      assert.equal(fsState.role, "dialog");
      assert.equal(fsState.modal, "true");
      assert.equal(fsState.bodyOverflow, "hidden", "Background scroll must be locked in fullscreen");
      assert.equal(fsState.activeAria, "Close full screen evidence map");

      await cdp.pressKey("Escape");
      await cdp.waitFor("!document.querySelector('.evidence-map-fullscreen')", {
        label: "fullscreen closed via Escape",
      });
      const restoredLabel = await cdp.evalJs(
        "(document.activeElement?.textContent || '').trim()"
      );
      assert.ok(restoredLabel.includes("Full screen"), "Escape must restore focus to Full screen trigger");

      // Click claim node C1 -> verify Source Drawer opens with Source 1 & C1 highlighted
      await cdp.evalJs(`document.querySelector('.react-flow__node[data-id="C1"]')?.click()`);
      await cdp.waitFor("Boolean(document.querySelector('mark[data-claim-id=\"C1\"]'))", {
        label: "node click opened Source Drawer on C1",
      });

      // Reset theme to Light / Blue for subsequent tests
      await cdp.clickButtonByText("Settings");
      await cdp.clickButtonByText("Light");
      await cdp.evalJs(`document.querySelector('button[aria-label="Blue accent"]')?.click()`);
      await cdp.pressKey("Escape");

      // Switch to second report via SPA navigation -> verify disclosure reset & isolated map state
      await cdp.evalJs(`(() => {
        window.history.pushState({}, '', '/runs/run_second_gate_02');
        window.dispatchEvent(new PopStateEvent('popstate'));
      })()`);
      await cdp.waitFor("document.querySelector('#report-title')?.textContent?.includes('ÉNERGIE')", {
        label: "switched to second report",
      });
      const disclosureAfterSwitch = await cdp.evalJs(
        "[...document.querySelectorAll('button')].find((b) => b.textContent?.includes('Sources used here'))?.getAttribute('aria-expanded')"
      );
      assert.equal(
        disclosureAfterSwitch,
        "false",
        "Section disclosure must reset to collapsed when switching reports"
      );
    });

    // -----------------------------------------------------------------------
    // Flow 6: Responsive containment at 320px / 390px / 768px / 1280px
    // -----------------------------------------------------------------------
    await runFlow("6. responsive layout containment (320 / 390 / 768 / 1280)", cdp, async () => {
      await cdp.goto(`${baseUrl}/runs/run_wide_gate_01`);
      await cdp.waitFor("Boolean(document.querySelector('.prose-table-wrap'))", {
        label: "wide table rendered",
      });

      for (const [w, h, mobile] of [
        [320, 667, true],
        [390, 844, true],
        [768, 1024, false],
        [1280, 800, false],
      ]) {
        await cdp.setViewport(w, h, mobile);
        await sleep(60);
        const layout = await cdp.evalJs(`(() => {
          const tableWrap = document.querySelector('.prose-table-wrap');
          const pre = document.querySelector('.prose-report pre');
          return {
            docScrollWidth: document.documentElement.scrollWidth,
            innerWidth: window.innerWidth,
            tableTabIndex: tableWrap?.tabIndex,
            tableScrollWidth: tableWrap?.scrollWidth || 0,
            tableClientWidth: tableWrap?.clientWidth || 0,
            preTabIndex: pre?.tabIndex,
            preScrollWidth: pre?.scrollWidth || 0,
            preClientWidth: pre?.clientWidth || 0,
          };
        })()`);
        assert.ok(
          layout.docScrollWidth <= w,
          `Horizontal overflow at ${w}px: scrollWidth=${layout.docScrollWidth} > ${w}`
        );
        if (w === 320) {
          assert.equal(layout.tableTabIndex, 0, "Table scroll wrapper must be keyboard-focusable");
          assert.ok(
            layout.tableScrollWidth > layout.tableClientWidth,
            "Wide 6-column table should scroll locally inside .prose-table-wrap at 320px"
          );
          assert.equal(layout.preTabIndex, 0, "Code block <pre> must be keyboard-focusable");
          assert.ok(
            layout.preScrollWidth > layout.preClientWidth,
            "Long code block should scroll locally inside <pre> at 320px"
          );
        }
      }
    });

    // -----------------------------------------------------------------------
    // Flow 7: Print / PDF media emulation & link safety
    // -----------------------------------------------------------------------
    await runFlow("7. print / PDF media emulation & link safety", cdp, async () => {
      await cdp.setViewport(794, 1123, false);
      await cdp.goto(`${baseUrl}/runs/run_wide_gate_01`);
      await cdp.waitFor("Boolean(document.querySelector('.prose-report table'))", {
        label: "report table ready for print",
      });

      await cdp.emulateMedia("print");
      await sleep(80);
      try {
        const printCheck = await cdp.evalJs(`(() => {
          const article = document.querySelector('article[aria-labelledby="report-title"]');
          const table = document.querySelector('.prose-report table');
          const safeProseLink = [...document.querySelectorAll('.prose-report a')].find(
            (a) => a.getAttribute('href') === 'https://example.org/protocol'
          );
          const printSourcesSection = [...document.querySelectorAll('article section')].find(
            (s) => s.querySelector('h2')?.textContent?.trim() === 'Sources'
          );
          const printSourceLink = printSourcesSection?.querySelector(
            'a[href="https://example.org/studies/wide-battery-bench"]'
          );
          const printSourceAfter = printSourceLink
            ? getComputedStyle(printSourceLink, '::after').content
            : null;
          const unsafeAnchor = [...document.querySelectorAll('a')].find((a) =>
            (a.getAttribute('href') || '').toLowerCase().startsWith('javascript:')
          );
          const unsafeTextVisible = document.body.innerText.includes('Unsafe Link');
          return {
            articleWidth: article?.getBoundingClientRect().width || 0,
            tableWidth: table?.getBoundingClientRect().width || 0,
            safeProseLinkFound: Boolean(safeProseLink),
            printSourceLinkFound: Boolean(printSourceLink),
            printSourceHasNoPrintUrl: Boolean(printSourceLink?.classList.contains('no-print-url')),
            printSourceAfter,
            unsafeAnchorFound: Boolean(unsafeAnchor),
            unsafeTextVisible,
          };
        })()`);
        assert.ok(
          printCheck.tableWidth <= printCheck.articleWidth + 2,
          `Print table overflowed article: table=${printCheck.tableWidth}, article=${printCheck.articleWidth}`
        );
        assert.equal(printCheck.safeProseLinkFound, true, "Safe protocol link missing");
        assert.equal(printCheck.printSourceLinkFound, true, "Print Sources safe link missing");
        assert.equal(
          printCheck.printSourceHasNoPrintUrl,
          true,
          "Print Sources safe link should carry no-print-url class"
        );
        assert.ok(
          printCheck.printSourceAfter === "none" || printCheck.printSourceAfter === "",
          `Print source URL must not duplicate via ::after (got ${printCheck.printSourceAfter})`
        );
        assert.equal(printCheck.unsafeAnchorFound, false, "javascript: URL must never render as <a>");
        assert.equal(printCheck.unsafeTextVisible, true, "Unsafe link label should remain inert text");
      } finally {
        await cdp.emulateMedia("");
      }
    });

    // -----------------------------------------------------------------------
    // Flow 8: Keyboard a11y, short-viewport Settings, Citation stability & focus handoff
    // -----------------------------------------------------------------------
    await runFlow("8. keyboard a11y, Settings trap/scroll & CitationChip focus handoff", cdp, async () => {
      await cdp.setViewport(1280, 800, false);
      await cdp.goto(`${baseUrl}/runs/run_wide_gate_01`);
      await cdp.waitFor("Boolean(document.querySelector('button.cite-chip'))", {
        label: "wide report ready for a11y checks",
      });

      // Closed Settings popover must not be mounted in DOM
      assert.equal(
        await cdp.evalJs("document.getElementById('settings-menu') === null"),
        true,
        "Closed Settings popover must not remain in DOM"
      );

      // Open Settings -> focus moves inside -> Shift+Tab wraps -> Escape restores trigger focus
      await cdp.clickButtonByText("Settings");
      await cdp.waitFor("Boolean(document.getElementById('settings-menu'))", {
        label: "settings dialog opened",
      });
      assert.equal(
        await cdp.evalJs("document.activeElement?.getAttribute('aria-label')"),
        "Close settings",
        "Opening Settings should focus Close settings button"
      );
      await cdp.pressKey("Tab", { shift: true });
      const insideMenu = await cdp.evalJs(
        "Boolean(document.getElementById('settings-menu')?.contains(document.activeElement))"
      );
      assert.equal(insideMenu, true, "Shift+Tab must remain trapped inside Settings dialog");
      await cdp.pressKey("Escape");
      await cdp.waitFor("document.getElementById('settings-menu') === null", {
        label: "settings closed on Escape",
      });
      assert.equal(
        await cdp.evalJs("document.activeElement?.getAttribute('aria-label')"),
        "Settings",
        "Escape from Settings must restore focus to Settings trigger"
      );

      // Short viewport (667x375): Shift+Tab focuses Clear saved results within visible viewport
      await cdp.setViewport(667, 375, false);
      await sleep(50);
      await cdp.clickButtonByText("Settings");
      await cdp.waitFor("Boolean(document.getElementById('settings-menu'))", {
        label: "settings dialog on short viewport",
      });
      await cdp.pressKey("Tab", { shift: true });
      const shortVpState = await cdp.evalJs(`(() => {
        const el = document.activeElement;
        const rect = el?.getBoundingClientRect();
        return {
          text: (el?.textContent || '').trim(),
          top: rect?.top ?? -1,
          bottom: rect?.bottom ?? 9999,
        };
      })()`);
      assert.equal(shortVpState.text, "Clear saved results");
      assert.ok(
        shortVpState.top >= 0 && shortVpState.bottom <= 375,
        `Clear saved results clipped on 667x375 viewport: top=${shortVpState.top}, bottom=${shortVpState.bottom}`
      );
      await cdp.pressKey("Escape");

      // CitationChip dialog stays open across delayed /api/health metadata completion
      await fetch(`${baseUrl}/api/test-control/health-delay?ms=350`, { method: "POST" });
      try {
        await cdp.setViewport(1280, 800, false);
        await cdp.goto(`${baseUrl}/runs/run_wide_gate_01`);
        await cdp.waitFor("Boolean(document.querySelector('button.cite-chip'))", {
          label: "citation chip visible during pending health",
        });
        await cdp.evalJs("document.querySelector('button.cite-chip').click()");
        await cdp.waitFor("Boolean(document.querySelector('.cite-popover'))", {
          label: "citation popover opened while health pending",
        });
        // Wait past the 350ms delayed /api/health response
        await sleep(600);
        assert.equal(
          await cdp.evalJs("Boolean(document.querySelector('.cite-popover'))"),
          true,
          "Open citation dialog must survive metadata reload without remounting/closing"
        );
      } finally {
        await fetch(`${baseUrl}/api/test-control/health-delay?ms=0`, { method: "POST" });
      }

      // Desktop Read in source -> focus lands explicitly on <mark data-claim-id>, Space/Enter toggle
      await cdp.clickButtonByText("Read in source");
      await cdp.waitFor(
        "document.activeElement?.tagName === 'MARK' && Boolean(document.activeElement?.dataset?.claimId)",
        { label: "desktop Read in source focuses <mark> receipt" }
      );
      // Wait for Read-in-source smooth scroll to settle before asserting Space causes no scroll
      await sleep(350);
      const beforeToggle = await cdp.evalJs(`({
        claimId: document.activeElement?.dataset?.claimId,
        pressed: document.activeElement?.getAttribute('aria-pressed'),
        scrollY: window.scrollY,
      })`);
      assert.equal(beforeToggle.pressed, "true");
      await cdp.pressKey(" ");
      const afterSpace = await cdp.evalJs(`({
        pressed: document.activeElement?.getAttribute('aria-pressed'),
        scrollY: window.scrollY,
      })`);
      assert.equal(afterSpace.pressed, "false", "Space must toggle <mark> aria-pressed");
      assert.equal(afterSpace.scrollY, beforeToggle.scrollY, "Space on <mark> must not scroll page");
      await cdp.pressKey("Enter");
      assert.equal(
        await cdp.evalJs("document.activeElement?.getAttribute('aria-pressed')"),
        "true",
        "Enter must toggle <mark> aria-pressed back to true"
      );

      // Mobile (390x844) Read in source -> focus lands explicitly on <mark> (never BODY)
      await cdp.setViewport(390, 844, true);
      await cdp.goto(`${baseUrl}/runs/run_wide_gate_01`);
      await cdp.waitFor("Boolean(document.querySelector('button.cite-chip'))", {
        label: "mobile citation chip visible",
      });
      await cdp.evalJs("document.querySelector('button.cite-chip').click()");
      await cdp.waitFor("Boolean(document.querySelector('.cite-popover'))", {
        label: "mobile citation sheet opened",
      });
      await cdp.clickButtonByText("Read in source");
      await cdp.waitFor(
        "document.activeElement?.tagName === 'MARK' && Boolean(document.activeElement?.dataset?.claimId)",
        { label: "mobile Read in source focuses <mark> receipt" }
      );
    });

    console.log("\nAll 8 integrated Chromium browser regression flows PASSED.");
  } finally {
    await browser.close();
    await server.stop();
  }
}

main().catch((err) => {
  console.error(`\nFAIL: ${err instanceof Error ? err.stack || err.message : String(err)}`);
  process.exit(1);
});
