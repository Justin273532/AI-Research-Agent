"""Offline release verification gate tests (packaged static assets, workflow policy, mock server)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import socket
import subprocess
import sys

import pytest

from evidentia.models.schemas import ResearchReport
from evidentia.storage.database import Database
from evidentia.storage.trace_store import TraceStore

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = REPO_ROOT / "src" / "evidentia" / "api" / "static"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "offline-verification.yml"
MOCK_SERVER_PATH = REPO_ROOT / "scripts" / "mock_workbench_server.py"
WEB_PACKAGE_JSON = REPO_ROOT / "web" / "package.json"


def _load_mock_server_module():
    spec = importlib.util.spec_from_file_location("mock_workbench_server", MOCK_SERVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_packaged_static_bundle_matches_csp_and_assets_exist():
    index_path = STATIC_DIR / "index.html"
    assert index_path.is_file(), "Packaged static index.html is missing"
    html = index_path.read_text(encoding="utf-8")

    script_tags = re.findall(r"<script\b([^>]*)>(.*?)</script>", html, flags=re.IGNORECASE | re.DOTALL)
    assert len(script_tags) >= 2, "Expected theme-init and main module scripts in packaged index.html"

    referenced_assets: list[str] = []
    for attrs, body in script_tags:
        assert body.strip() == "", "Inline <script> body violates strict CSP script-src 'self'"
        src_match = re.search(r'\bsrc=["\']([^"\']+)["\']', attrs)
        assert src_match is not None, "Every <script> tag must reference an external local asset"
        referenced_assets.append(src_match.group(1))

    for href in re.findall(r'<link\b[^>]*rel=["\']stylesheet["\'][^>]*href=["\']([^"\']+)["\']', html):
        referenced_assets.append(href)

    assert "/assets/theme-init.js" in referenced_assets
    for rel_url in referenced_assets:
        assert rel_url.startswith("/assets/"), f"Unexpected non-local static asset URL: {rel_url}"
        asset_file = STATIC_DIR / rel_url.lstrip("/")
        assert asset_file.is_file(), f"Referenced packaged asset missing on disk: {asset_file}"
        assert asset_file.stat().st_size > 0


def test_offline_workflow_remains_manual_locked_and_includes_browser_gate():
    content = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "workflow_dispatch:" in content
    # Must NEVER auto-trigger on push or pull_request (zero unapproved hosted CI spend)
    assert re.search(r"(?m)^\s*push\s*:", content) is None
    assert re.search(r"(?m)^\s*pull_request\s*:", content) is None
    assert "uv sync --locked --extra dev" in content
    assert "npm ci --ignore-scripts --no-audit --no-fund" in content
    assert "git diff --exit-code -- src/evidentia/api/static" in content
    assert "npm run test:browser" in content


def test_lockfiles_and_browser_script_exist_without_extra_runtime_deps():
    assert (REPO_ROOT / "uv.lock").is_file()
    assert (REPO_ROOT / "web" / "package-lock.json").is_file()
    assert (REPO_ROOT / "web" / "scripts" / "browser-regression.mjs").is_file()

    pkg = json.loads(WEB_PACKAGE_JSON.read_text(encoding="utf-8"))
    assert pkg["scripts"]["test:browser"] == "node scripts/browser-regression.mjs"
    # Zero browser automation dependencies added to package.json (uses Node built-in CDP WS)
    all_deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
    for forbidden in ("playwright", "puppeteer", "selenium-webdriver", "cypress"):
        assert forbidden not in all_deps


def test_mock_server_loopback_guard_and_fixtures_are_strictly_offline(tmp_path):
    mod = _load_mock_server_module()

    assert mod.is_loopback_host("127.0.0.1") is True
    assert mod.is_loopback_host("::1") is True
    assert mod.is_loopback_host("localhost") is True
    assert mod.is_loopback_host("0.0.0.0") is False
    assert mod.is_loopback_host("8.8.8.8") is False
    assert mod.is_loopback_host("example.com") is False
    assert mod.is_loopback_host("10.0.0.1") is False

    settings = mod.OfflineMockSettings(_env_file=None, evidentia_db_path=str(tmp_path / "gate.db"))
    assert settings.gemini_api_key == ""
    assert settings.groq_api_key == ""
    assert settings.openrouter_api_key == ""
    assert settings.tavily_api_key == ""
    assert settings.configured_llm_providers() == ["mock-offline"]

    wide = mod.build_wide_gate_report()
    assert wide.run_id == "run_wide_gate_01"
    assert any(s.url.startswith("javascript:") for s in wide.sources)
    assert any(s.url.startswith("https://") for s in wide.sources)
    assert len(wide.evidence_graph.conflicts) == 1
    assert "| ArchitectureVariant |" in wide.sections[0].content_markdown

    secondary = mod.build_secondary_gate_report()
    assert secondary.run_id == "run_second_gate_02"
    assert "ÉNERGIE" in secondary.topic and "Ångström" in secondary.topic

    # Verify the mock server's loopback-only guard blocks external DNS/connect cleanly
    restore = mod.install_loopback_only_network_guard()
    try:
        with pytest.raises(RuntimeError, match="non-loopback DNS"):
            socket.getaddrinfo("example.com", 443)
        with pytest.raises(RuntimeError, match="non-loopback gethostbyname"):
            socket.gethostbyname("example.com")
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(RuntimeError, match="non-loopback socket connect"):
                sock.connect(("93.184.216.34", 443))
        finally:
            sock.close()
    finally:
        restore()


def test_mock_server_refuses_existing_database_and_cli_db_path(tmp_path):
    mod = _load_mock_server_module()

    existing_db = tmp_path / "user_existing.db"
    store = TraceStore(Database.for_path(existing_db))
    sentinel_report = ResearchReport(
        run_id="run_existing_user_01",
        topic="Pre-existing user report that must stay untouched",
        executive_summary="User saved summary.",
    )
    store.save_report(sentinel_report)
    assert [r["run_id"] for r in store.list_runs(limit=10)] == ["run_existing_user_01"]

    with pytest.raises(FileExistsError, match="existing database path"):
        mod.configure_mock_server(existing_db)

    with pytest.raises(ValueError, match="temporary database path"):
        mod.validate_fresh_mock_db_path(Path(":memory:"))

    orphan_wal_base = tmp_path / "wal_only.db"
    Path(f"{orphan_wal_base}-wal").write_bytes(b"wal")
    with pytest.raises(FileExistsError, match="existing database path"):
        mod.validate_fresh_mock_db_path(orphan_wal_base)

    # CLI must reject --db-path and leave the pre-existing DB completely untouched
    proc = subprocess.run(
        [sys.executable, str(MOCK_SERVER_PATH), "--db-path", str(existing_db)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode != 0
    assert [r["run_id"] for r in store.list_runs(limit=10)] == ["run_existing_user_01"]

