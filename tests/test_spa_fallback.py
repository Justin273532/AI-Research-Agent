"""Regression tests for M3-03 safe SPA not-found fallback."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from evidentia.api import server
from evidentia.config import Settings

BROWSER_HTML_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Sec-Fetch-Dest": "document",
}


def _client(tmp_path: Path, monkeypatch) -> TestClient:
    db_path = tmp_path / "spa_fallback.db"
    monkeypatch.setattr(
        server,
        "get_settings",
        lambda: Settings(
            _env_file=None,
            evidentia_db_path=str(db_path),
            gemini_api_key="",
            groq_api_key="",
            openrouter_api_key="",
        ),
    )
    server.clear_storage_cache()
    return TestClient(server.app, base_url="http://127.0.0.1:8000")


def test_known_spa_routes_still_return_200_html(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    for path in ("/", "/history", "/quality", "/runs/run_abcd1234"):
        res = client.get(path, headers=BROWSER_HTML_HEADERS)
        assert res.status_code == 200, path
        assert res.headers["content-type"].startswith("text/html")
        assert '<div id="root">' in res.text
        assert "Content-Security-Policy" in res.headers


def _vary_tokens(response) -> set[str]:
    return {tok.strip().lower() for tok in response.headers.get("vary", "").split(",") if tok.strip()}


def test_unknown_eligible_html_get_routes_render_spa_not_found_with_404_status(
    tmp_path: Path, monkeypatch
) -> None:
    client = _client(tmp_path, monkeypatch)
    for path in ("/does-not-exist", "/nested/unknown/page", "/nested/unknown/page/", "/runs/x"):
        res = client.get(path, headers=BROWSER_HTML_HEADERS)
        assert res.status_code == 404, path
        assert res.headers["content-type"].startswith("text/html"), path
        assert '<div id="root">' in res.text
        assert res.headers.get("cache-control") == "no-cache"
        assert {"accept", "sec-fetch-dest"}.issubset(_vary_tokens(res))
        assert "Content-Security-Policy" in res.headers
        assert res.headers.get("x-content-type-options") == "nosniff"


def test_non_html_clients_receive_json_404_on_unknown_pages(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    for headers in (
        {"Accept": "application/json"},
        {"Accept": "*/*"},
        {"Accept": "text/html;q=0, */*;q=0.8"},
        {"Accept": "text/html;q=0,application/xhtml+xml"},
        {"Accept": "application/xhtml+xml"},
        {"Accept": "application/json, text/html;q=0.2"},
        {"Accept": "text/html", "Sec-Fetch-Dest": "empty"},
        {"Accept": "text/html", "Sec-Fetch-Dest": "script"},
    ):
        res = client.get("/does-not-exist", headers=headers)
        assert res.status_code == 404, headers
        assert res.headers["content-type"].startswith("application/json"), headers
        assert res.json() == {"detail": "Not Found"}
        assert res.headers.get("cache-control") == "no-cache"
        assert {"accept", "sec-fetch-dest"}.issubset(_vary_tokens(res))


def test_spa_not_found_vary_preserves_origin_for_cors_requests(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    cors_html = client.get(
        "/does-not-exist",
        headers={**BROWSER_HTML_HEADERS, "Origin": "http://localhost:5173"},
    )
    assert cors_html.status_code == 404
    assert cors_html.headers["content-type"].startswith("text/html")
    assert cors_html.headers.get("cache-control") == "no-cache"
    assert {"accept", "sec-fetch-dest", "origin"}.issubset(_vary_tokens(cors_html))

    cors_json = client.get(
        "/does-not-exist",
        headers={
            "Accept": "text/html",
            "Sec-Fetch-Dest": "empty",
            "Origin": "http://localhost:5173",
        },
    )
    assert cors_json.status_code == 404
    assert cors_json.headers["content-type"].startswith("application/json")
    assert cors_json.headers.get("cache-control") == "no-cache"
    assert {"accept", "sec-fetch-dest", "origin"}.issubset(_vary_tokens(cors_json))


def test_unknown_api_and_static_asset_requests_remain_true_404_even_with_html_accept(
    tmp_path: Path, monkeypatch
) -> None:
    client = _client(tmp_path, monkeypatch)
    for path in (
        "/api",
        "/api/does-not-exist",
        "/API/does-not-exist",
        "/api/runs/run_missing123",
        "/assets/missing-bundle.js",
        "/assets/missing-style.css",
        "/assets/nonexistent",
        "/favicon.ico",
        "/robots.txt",
        "/nested/missing.js",
        "/.well-known/security.txt",
        "/runs/..%2Fetc",
        "/foo/..%2fbar",
    ):
        res = client.get(path, headers=BROWSER_HTML_HEADERS)
        assert res.status_code == 404, path
        assert not res.headers["content-type"].startswith("text/html"), path
        assert '<div id="root">' not in res.text


def test_existing_static_assets_still_serve_successfully(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    res = client.get("/assets/theme-init.js")
    assert res.status_code == 200
    assert "javascript" in res.headers["content-type"]


def test_non_get_semantics_remain_unchanged(tmp_path: Path, monkeypatch) -> None:
    client = _client(tmp_path, monkeypatch)
    # Unknown paths must stay 404 (not turned into 405 by a catch-all GET route)
    for method in ("POST", "PUT", "DELETE", "PATCH"):
        res = client.request(method, "/does-not-exist", headers=BROWSER_HTML_HEADERS)
        assert res.status_code == 404, method
        assert res.headers["content-type"].startswith("application/json"), method

        api_res = client.request(method, "/api/does-not-exist", headers=BROWSER_HTML_HEADERS)
        assert api_res.status_code == 404, method
        assert api_res.headers["content-type"].startswith("application/json"), method

    # HEAD on unknown route stays 404 without HTML body
    head_res = client.head("/does-not-exist", headers=BROWSER_HTML_HEADERS)
    assert head_res.status_code == 404
    assert not head_res.headers.get("content-type", "").startswith("text/html")

    # Known GET-only routes keep 405 Method Not Allowed on POST
    post_history = client.post("/history", headers=BROWSER_HTML_HEADERS)
    assert post_history.status_code == 405
