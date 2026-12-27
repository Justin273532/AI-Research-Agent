"""Offline regression tests for pinned public fetches. No real DNS or network requests."""

from __future__ import annotations

import socket

import httpcore
import httpx

from evidentia import security
from evidentia.retrieval import extractor


def _dns_answer(address: str):
    return (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0))


async def test_fetch_pins_public_ip_and_preserves_host_on_each_redirect(monkeypatch) -> None:
    dns_hosts = []
    requests = []
    addresses = iter(("93.184.216.34", "1.1.1.1"))

    def resolve(host, *args, **kwargs):
        dns_hosts.append(host)
        return [_dns_answer(next(addresses))]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.headers["Host"] == "example.com:8443"
        assert request.extensions["sni_hostname"] == "example.com"
        assert request.headers["Accept-Encoding"] == "identity"
        if request.url.path == "/start":
            return httpx.Response(302, headers={"Location": "/article"})
        return httpx.Response(200, headers={"Content-Type": "text/plain"}, content=b"article text")

    real_client = httpx.AsyncClient

    def client(**kwargs):
        assert kwargs["trust_env"] is False
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(security.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(extractor.httpx, "AsyncClient", client)
    page = await extractor.fetch_and_extract_page("https://example.com:8443/start")
    assert page.text == "article text"
    assert dns_hosts == ["example.com", "example.com"]
    assert [req.url.host for req in requests] == ["93.184.216.34", "1.1.1.1"]
    assert [req.url.port for req in requests] == [8443, 8443]


async def test_fetch_rejects_mixed_dns_answers_before_opening_client(monkeypatch) -> None:
    def resolve(*args, **kwargs):
        return [_dns_answer("93.184.216.34"), _dns_answer("127.0.0.1")]

    clients = []

    def forbidden_client(**kwargs):
        clients.append(kwargs)
        raise AssertionError("The HTTP client must not be opened")

    monkeypatch.setattr(security.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(extractor.httpx, "AsyncClient", forbidden_client)
    assert await extractor.fetch_and_extract_url("https://example.com/article") == ""
    assert not clients


async def test_fetch_stops_on_unexpected_compression_before_reading(monkeypatch) -> None:
    reads = []

    class ForbiddenBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            reads.append(True)
            yield b"not actually compressed"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"Content-Type": "text/plain", "Content-Encoding": "gzip"}, stream=ForbiddenBody()
        )

    real_client = httpx.AsyncClient
    monkeypatch.setattr(security.socket, "getaddrinfo", lambda *a, **kw: [_dns_answer("93.184.216.34")])
    monkeypatch.setattr(extractor.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    assert await extractor.fetch_and_extract_url("https://example.com/article") == ""
    assert not reads

async def test_real_httpx_transport_uses_pinned_tcp_destination_and_original_tls_name(monkeypatch) -> None:
    """Instrument the actual HTTPX/HTTPcore connection stack, not a real network."""
    connections = []
    tls_names = []
    sent = []

    class FakeStream(httpcore.AsyncNetworkStream):
        def __init__(self):
            self.response = b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 4\r\n\r\ntext"

        async def read(self, max_bytes, timeout=None):
            data, self.response = self.response[:max_bytes], self.response[max_bytes:]
            return data

        async def write(self, buffer, timeout=None):
            sent.append(buffer)

        async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
            assert ssl_context.check_hostname is True
            tls_names.append(server_hostname)
            return self

        async def aclose(self):
            pass

        def get_extra_info(self, info):
            return None

    class FakeNetwork(httpcore.AsyncNetworkBackend):
        async def connect_tcp(self, host, port, **kwargs):
            connections.append((host, port))
            return FakeStream()

    real_client = httpx.AsyncClient
    def client(**kwargs):
        transport = httpx.AsyncHTTPTransport(trust_env=False)
        # Test-only instrumentation of the actual connection pool.
        transport._pool._network_backend = FakeNetwork()
        return real_client(transport=transport, **kwargs)

    monkeypatch.setattr(security.socket, "getaddrinfo", lambda *a, **kw: [_dns_answer("93.184.216.34")])
    monkeypatch.setattr(extractor.httpx, "AsyncClient", client)
    assert await extractor.fetch_and_extract_url("https://example.com/article") == "text"
    assert connections == [("93.184.216.34", 443)]
    assert tls_names == ["example.com"]
    assert b"Host: example.com" in b"".join(sent)
