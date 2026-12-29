import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseRoute, runPath } from "../src/lib/router.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");
const repoDir = path.resolve(webDir, "..");

test("parseRoute recognizes known routes and maps unknown paths to notfound", () => {
  assert.deepEqual(parseRoute("/"), { name: "home" });
  assert.deepEqual(parseRoute("/history"), { name: "history" });
  assert.deepEqual(parseRoute("/history/"), { name: "history" });
  assert.deepEqual(parseRoute("/quality"), { name: "quality" });
  assert.deepEqual(parseRoute("/quality/"), { name: "quality" });
  assert.deepEqual(parseRoute("/runs/run_abcd1234"), { name: "run", runId: "run_abcd1234" });
  assert.deepEqual(parseRoute("/runs/run_abcd1234/"), { name: "run", runId: "run_abcd1234" });
  assert.equal(runPath("run_abcd1234"), "/runs/run_abcd1234");

  for (const unknown of [
    "/does-not-exist",
    "/nested/unknown/page",
    "/runs/x",
    "/runs/run_abcd1234/extra",
    "/api/unknown",
    "/assets/missing.js",
  ]) {
    assert.deepEqual(parseRoute(unknown), { name: "notfound" }, unknown);
  }
});

test("App renders usable not-found view with navigation actions and sets Page not found title", () => {
  const appSource = fs.readFileSync(path.join(webDir, "src/App.tsx"), "utf8");
  assert.match(appSource, /else if \(route\.name === "notfound"\) title = `Page not found · \$\{base\}`;/);
  assert.match(appSource, /title="Page not found"/);
  assert.match(appSource, /Go to research/);
  assert.match(appSource, /Open history/);

  const assetsDir = path.join(repoDir, "src", "evidentia", "api", "static", "assets");
  const jsFiles = fs.readdirSync(assetsDir).filter((f) => f.endsWith(".js"));
  assert.ok(jsFiles.length > 0);
  const bundle = jsFiles.map((f) => fs.readFileSync(path.join(assetsDir, f), "utf8")).join("\n");
  assert.match(bundle, /Page not found/);
  assert.match(bundle, /This address doesn't match any page in Evidentia/);
});
