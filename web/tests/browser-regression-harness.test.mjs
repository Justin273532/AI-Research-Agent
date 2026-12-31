import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WEB_DIR = path.resolve(__dirname, "..");
const REPO_ROOT = path.resolve(WEB_DIR, "..");
const RUNNER_SCRIPT = path.join(WEB_DIR, "scripts", "browser-regression.mjs");

function resolvePythonBin() {
  const envPy = process.env.EVIDENTIA_PYTHON?.trim();
  if (envPy && fs.existsSync(envPy)) return envPy;
  const venvPy = path.join(REPO_ROOT, ".venv", "bin", "python");
  if (fs.existsSync(venvPy)) return venvPy;
  return "python3";
}

function isProcessAlive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return err?.code !== "ESRCH";
  }
}

function createRecordingPythonWrapper(tmpDir, pidFile) {
  const realPython = resolvePythonBin();
  const wrapperPath = path.join(tmpDir, "python-wrapper.sh");
  const script = [
    "#!/usr/bin/env bash",
    `echo "$$" > "${pidFile}"`,
    `exec "${realPython}" "$@"`,
    "",
  ].join("\n");
  fs.writeFileSync(wrapperPath, script, { mode: 0o755 });
  return wrapperPath;
}

test("browser regression runner terminates mock server when Chromium exits during startup", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "evidentia-harness-crash-"));
  try {
    const pidFile = path.join(tmpDir, "mock-server.pid");
    const pyWrapper = createRecordingPythonWrapper(tmpDir, pidFile);
    const crashingChrome = path.join(tmpDir, "crashing-chrome.sh");
    fs.writeFileSync(
      crashingChrome,
      "#!/usr/bin/env bash\necho 'Simulated Chromium startup crash' >&2\nexit 1\n",
      { mode: 0o755 }
    );

    const res = spawnSync(process.execPath, [RUNNER_SCRIPT], {
      cwd: WEB_DIR,
      encoding: "utf8",
      timeout: 20_000,
      env: {
        ...process.env,
        EVIDENTIA_PYTHON: pyWrapper,
        EVIDENTIA_CHROMIUM_PATH: crashingChrome,
      },
    });

    assert.equal(res.status, 1, `Expected exit code 1, got ${res.status}\nstderr:\n${res.stderr}`);
    assert.ok(fs.existsSync(pidFile), "Mock workbench server should have started before Chromium failed");
    const mockPid = Number(fs.readFileSync(pidFile, "utf8").trim());
    assert.ok(Number.isInteger(mockPid) && mockPid > 0, `Invalid recorded mock PID: ${mockPid}`);
    assert.equal(
      isProcessAlive(mockPid),
      false,
      `Mock workbench server PID ${mockPid} leaked after Chromium startup crash`
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("browser regression runner terminates mock server when Chromium spawn fails (EACCES)", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "evidentia-harness-eacces-"));
  try {
    const pidFile = path.join(tmpDir, "mock-server.pid");
    const pyWrapper = createRecordingPythonWrapper(tmpDir, pidFile);
    const nonExecutableChrome = path.join(tmpDir, "not-executable-chrome");
    fs.writeFileSync(nonExecutableChrome, "not executable", { mode: 0o644 });

    const res = spawnSync(process.execPath, [RUNNER_SCRIPT], {
      cwd: WEB_DIR,
      encoding: "utf8",
      timeout: 20_000,
      env: {
        ...process.env,
        EVIDENTIA_PYTHON: pyWrapper,
        EVIDENTIA_CHROMIUM_PATH: nonExecutableChrome,
      },
    });

    assert.equal(res.status, 1, `Expected exit code 1 on EACCES spawn, got ${res.status}`);
    assert.ok(fs.existsSync(pidFile), "Mock workbench server should have started before spawn error");
    const mockPid = Number(fs.readFileSync(pidFile, "utf8").trim());
    assert.ok(Number.isInteger(mockPid) && mockPid > 0);
    assert.equal(
      isProcessAlive(mockPid),
      false,
      `Mock workbench server PID ${mockPid} leaked after Chromium spawn error`
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("browser regression runner fails closed with exit 2 without starting mock server when browser path is missing", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "evidentia-harness-missing-"));
  try {
    const pidFile = path.join(tmpDir, "mock-server.pid");
    const pyWrapper = createRecordingPythonWrapper(tmpDir, pidFile);

    const res = spawnSync(process.execPath, [RUNNER_SCRIPT], {
      cwd: WEB_DIR,
      encoding: "utf8",
      timeout: 10_000,
      env: {
        ...process.env,
        EVIDENTIA_PYTHON: pyWrapper,
        EVIDENTIA_CHROMIUM_PATH: path.join(tmpDir, "does-not-exist"),
      },
    });

    assert.equal(res.status, 2);
    assert.match(res.stderr, /BLOCKED:/);
    assert.equal(fs.existsSync(pidFile), false, "Mock server must not start when Chromium path is missing");
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
