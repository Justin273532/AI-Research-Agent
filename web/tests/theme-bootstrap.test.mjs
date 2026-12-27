import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(here, "..");
const repoRoot = path.resolve(webDir, "..");
const sourceBootstrapPath = path.join(webDir, "public", "assets", "theme-init.js");
const packagedStaticDir = path.join(repoRoot, "src", "evidentia", "api", "static");
const packagedBootstrapPath = path.join(packagedStaticDir, "assets", "theme-init.js");
const bootstrapCode = fs.readFileSync(sourceBootstrapPath, "utf8");

function runBootstrap({ stored = {}, systemDark = false, matchMediaAvailable = true, throwOnStorage = false } = {}) {
  const attrs = { "data-theme": "light", "data-accent": "blue" };
  const sandbox = {
    localStorage: {
      getItem(key) {
        if (throwOnStorage) throw new Error("SecurityError");
        return Object.prototype.hasOwnProperty.call(stored, key) ? stored[key] : null;
      },
    },
    window: matchMediaAvailable
      ? {
          matchMedia(query) {
            assert.equal(query, "(prefers-color-scheme: dark)");
            return { matches: systemDark };
          },
        }
      : {},
    document: {
      documentElement: {
        setAttribute(name, value) {
          attrs[name] = value;
        },
      },
    },
  };
  vm.runInNewContext(bootstrapCode, sandbox);
  return attrs;
}

test("theme bootstrap honors explicit light and dark preferences over OS scheme", () => {
  assert.deepEqual(
    runBootstrap({ stored: { evidentia_theme: "light", evidentia_accent: "ocean" }, systemDark: true }),
    { "data-theme": "light", "data-accent": "ocean" }
  );
  assert.deepEqual(
    runBootstrap({ stored: { evidentia_theme: "dark", evidentia_accent: "plum" }, systemDark: false }),
    { "data-theme": "dark", "data-accent": "plum" }
  );
});

test("theme bootstrap resolves system and missing preferences from prefers-color-scheme", () => {
  assert.deepEqual(runBootstrap({ stored: { evidentia_theme: "system" }, systemDark: true }), {
    "data-theme": "dark",
    "data-accent": "blue",
  });
  assert.deepEqual(runBootstrap({ stored: { evidentia_theme: "system" }, systemDark: false }), {
    "data-theme": "light",
    "data-accent": "blue",
  });
  assert.deepEqual(runBootstrap({ stored: {}, systemDark: true }), {
    "data-theme": "dark",
    "data-accent": "blue",
  });
  assert.deepEqual(runBootstrap({ stored: { evidentia_theme: "invalid" }, systemDark: true }), {
    "data-theme": "dark",
    "data-accent": "blue",
  });
});

test("theme bootstrap validates accent allowlist and survives restricted storage or missing matchMedia", () => {
  for (const accent of ["blue", "ocean", "plum", "ink"]) {
    assert.equal(runBootstrap({ stored: { evidentia_accent: accent } })["data-accent"], accent);
  }
  assert.equal(runBootstrap({ stored: { evidentia_accent: "crimson" } })["data-accent"], "blue");
  assert.deepEqual(runBootstrap({ throwOnStorage: true, systemDark: true }), {
    "data-theme": "light",
    "data-accent": "blue",
  });
  assert.deepEqual(runBootstrap({ matchMediaAvailable: false }), {
    "data-theme": "light",
    "data-accent": "blue",
  });
});

test("source and packaged HTML load blocking external theme bootstrap with zero inline scripts", () => {
  assert.equal(fs.readFileSync(packagedBootstrapPath, "utf8"), bootstrapCode);

  for (const htmlPath of [path.join(webDir, "index.html"), path.join(packagedStaticDir, "index.html")]) {
    const html = fs.readFileSync(htmlPath, "utf8");
    const scripts = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)];
    assert.ok(scripts.length >= 2, `Expected bootstrap and app scripts in ${htmlPath}`);

    for (const [, attrs, body] of scripts) {
      assert.equal(body.trim(), "", `Inline script body disallowed in ${htmlPath}`);
      assert.match(attrs, /\bsrc=["']\/(?:assets\/|src\/)/i, `Expected same-origin script src in ${htmlPath}`);
    }

    const firstAttrs = scripts[0][1];
    assert.match(firstAttrs, /\bsrc=["']\/assets\/theme-init\.js["']/);
    assert.doesNotMatch(firstAttrs, /\b(?:async|defer|type=["']module["'])\b/i);
  }
});
