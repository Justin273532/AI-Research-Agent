import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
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

async function waitForFile(filePath, timeoutMs = 10_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (fs.existsSync(filePath)) {
      const content = fs.readFileSync(filePath, "utf8").trim();
      if (content) return content;
    }
    await new Promise((resolve) => setTimeout(resolve, 25));
  }
  throw new Error(`Timed out waiting for ${filePath}`);
}

function waitForExit(proc, timeoutMs = 10_000) {
  return new Promise((resolve, reject) => {
    if (proc.exitCode !== null || proc.signalCode !== null) {
      resolve({ code: proc.exitCode, signal: proc.signalCode });
      return;
    }
    const timer = setTimeout(() => {
      try {
        proc.kill("SIGKILL");
      } catch {
        // ignore
      }
      reject(new Error(`Process ${proc.pid} did not exit within ${timeoutMs}ms`));
    }, timeoutMs);
    proc.once("exit", (code, signal) => {
      clearTimeout(timer);
      resolve({ code, signal });
    });
  });
}

function killIfAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return;
  try {
    process.kill(pid, "SIGKILL");
  } catch {
    // already gone
  }
}

test("browser regression runner cleans up spawned mock server when interrupted before READY", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "evidentia-harness-int-srv-"));
  let serverPid = 0;
  let runner = null;
  try {
    const serverPidFile = path.join(tmpDir, "slow-server.pid");
    const chromePidFile = path.join(tmpDir, "never-chrome.pid");
    const slowPython = path.join(tmpDir, "slow-python.sh");
    fs.writeFileSync(
      slowPython,
      [
        "#!/usr/bin/env bash",
        `echo "$$" > "${serverPidFile}"`,
        "exec sleep 30",
        "",
      ].join("\n"),
      { mode: 0o755 }
    );
    const dummyChrome = path.join(tmpDir, "dummy-chrome.sh");
    fs.writeFileSync(
      dummyChrome,
      `#!/usr/bin/env bash\necho "$$" > "${chromePidFile}"\nexit 0\n`,
      { mode: 0o755 }
    );

    runner = spawn(process.execPath, [RUNNER_SCRIPT], {
      cwd: WEB_DIR,
      stdio: ["ignore", "pipe", "pipe"],
      env: {
        ...process.env,
        TMPDIR: tmpDir,
        EVIDENTIA_PYTHON: slowPython,
        EVIDENTIA_CHROMIUM_PATH: dummyChrome,
      },
    });

    serverPid = Number(await waitForFile(serverPidFile, 10_000));
    assert.ok(Number.isInteger(serverPid) && serverPid > 0);
    assert.equal(isProcessAlive(serverPid), true, "Mock server should be alive while starting");

    runner.kill("SIGTERM");
    const result = await waitForExit(runner, 10_000);
    assert.equal(result.code, 143, `Expected SIGTERM exit code 143, got ${JSON.stringify(result)}`);
    assert.equal(
      isProcessAlive(serverPid),
      false,
      `Spawned mock server PID ${serverPid} leaked after SIGTERM during server startup`
    );
    assert.equal(
      fs.existsSync(chromePidFile),
      false,
      "Browser must not be spawned after cancellation during server startup"
    );
  } finally {
    killIfAlive(serverPid);
    if (runner && runner.exitCode === null) killIfAlive(runner.pid);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("browser regression runner cleans up mock server, Chromium, and temp dir when interrupted during browser startup", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "evidentia-harness-int-chr-"));
  let serverPid = 0;
  let chromePid = 0;
  let runner = null;
  try {
    const serverPidFile = path.join(tmpDir, "mock-server.pid");
    const chromePidFile = path.join(tmpDir, "slow-chrome.pid");
    const pyWrapper = createRecordingPythonWrapper(tmpDir, serverPidFile);
    const slowChrome = path.join(tmpDir, "slow-chrome.sh");
    fs.writeFileSync(
      slowChrome,
      [
        "#!/usr/bin/env bash",
        `echo "$$" > "${chromePidFile}"`,
        "exec sleep 30",
        "",
      ].join("\n"),
      { mode: 0o755 }
    );

    runner = spawn(process.execPath, [RUNNER_SCRIPT], {
      cwd: WEB_DIR,
      stdio: ["ignore", "pipe", "pipe"],
      env: {
        ...process.env,
        TMPDIR: tmpDir,
        EVIDENTIA_PYTHON: pyWrapper,
        EVIDENTIA_CHROMIUM_PATH: slowChrome,
      },
    });

    serverPid = Number(await waitForFile(serverPidFile, 10_000));
    chromePid = Number(await waitForFile(chromePidFile, 10_000));
    assert.ok(Number.isInteger(serverPid) && serverPid > 0);
    assert.ok(Number.isInteger(chromePid) && chromePid > 0);
    assert.equal(isProcessAlive(serverPid), true);
    assert.equal(isProcessAlive(chromePid), true);

    runner.kill("SIGTERM");
    const result = await waitForExit(runner, 10_000);
    assert.equal(result.code, 143, `Expected SIGTERM exit code 143, got ${JSON.stringify(result)}`);
    assert.equal(
      isProcessAlive(chromePid),
      false,
      `Spawned Chromium PID ${chromePid} leaked after SIGTERM during browser startup`
    );
    assert.equal(
      isProcessAlive(serverPid),
      false,
      `Mock workbench server PID ${serverPid} leaked after SIGTERM during browser startup`
    );
    const leftoverTempDirs = fs
      .readdirSync(tmpDir)
      .filter((name) => name.startsWith("evidentia-cdp-"));
    assert.deepEqual(leftoverTempDirs, [], "Chromium temp profile dir should be cleaned up");
  } finally {
    killIfAlive(chromePid);
    killIfAlive(serverPid);
    if (runner && runner.exitCode === null) killIfAlive(runner.pid);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("browser regression runner handles repeated SIGINT during browser startup idempotently", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "evidentia-harness-sigint-"));
  let serverPid = 0;
  let chromePid = 0;
  let runner = null;
  try {
    const serverPidFile = path.join(tmpDir, "mock-server.pid");
    const chromePidFile = path.join(tmpDir, "slow-chrome.pid");
    const pyWrapper = createRecordingPythonWrapper(tmpDir, serverPidFile);
    const slowChrome = path.join(tmpDir, "slow-chrome.sh");
    fs.writeFileSync(
      slowChrome,
      [
        "#!/usr/bin/env bash",
        `echo "$$" > "${chromePidFile}"`,
        "exec sleep 30",
        "",
      ].join("\n"),
      { mode: 0o755 }
    );

    runner = spawn(process.execPath, [RUNNER_SCRIPT], {
      cwd: WEB_DIR,
      stdio: ["ignore", "pipe", "pipe"],
      env: {
        ...process.env,
        TMPDIR: tmpDir,
        EVIDENTIA_PYTHON: pyWrapper,
        EVIDENTIA_CHROMIUM_PATH: slowChrome,
      },
    });

    serverPid = Number(await waitForFile(serverPidFile, 10_000));
    chromePid = Number(await waitForFile(chromePidFile, 10_000));

    runner.kill("SIGINT");
    runner.kill("SIGINT");
    const result = await waitForExit(runner, 10_000);
    assert.equal(result.code, 130, `Expected SIGINT exit code 130, got ${JSON.stringify(result)}`);
    assert.equal(isProcessAlive(chromePid), false, "Chromium must not survive repeated SIGINT");
    assert.equal(isProcessAlive(serverPid), false, "Mock server must not survive repeated SIGINT");
  } finally {
    killIfAlive(chromePid);
    killIfAlive(serverPid);
    if (runner && runner.exitCode === null) killIfAlive(runner.pid);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
