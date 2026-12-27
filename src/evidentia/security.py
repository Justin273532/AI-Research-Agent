"""Centralized security utilities for EVIDENTIA.

Provides defense-in-depth across:
1. SSRF protection (strict public HTTP/HTTPS URL + DNS IP validation on every redirect hop).
2. Secret redaction (prevents API keys or Bearer tokens from leaking into logs, DB traces, or API errors).
3. Indirect prompt-injection framing & control-character stripping for untrusted scraped text.
4. XML safety checks against XXE and entity expansion (Billion Laughs) attacks.
5. Strict identifier & input validation helpers.
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
from pathlib import Path
import re
import socket
from urllib.parse import urlparse

MAX_FETCH_BYTES = 2 * 1024 * 1024  # 2 MiB hard response cap to prevent memory exhaustion
MAX_PDF_FETCH_BYTES = 8 * 1024 * 1024  # PDFs (papers, reports) are larger; still hard-capped
MAX_PDF_PAGES = 25  # Bound parsing work on untrusted PDFs
MAX_REDIRECT_HOPS = 3

_BLOCKED_HOSTNAMES = frozenset({
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
})

_BLOCKED_SUFFIXES = (
    ".local",
    ".localhost",
    ".internal",
    ".localdomain",
    ".home.arpa",
)

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"gsk_[0-9A-Za-z]{20,}"),
    re.compile(r"sk-or-[0-9A-Za-z\-_]{16,}"),
    re.compile(r"tvly-[0-9A-Za-z\-_]{16,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9\-._~+/]+=*"),
    re.compile(r'(?i)(api[_-]?key["\']?\s*[:=]\s*["\']?)[^"\'\s,}&]+'),
)

# Strip null bytes, C0 controls (except \n, \r, \t), and invisible Unicode bidi/zero-width chars
_INVISIBLE_CONTROL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]"
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{3,64}$")
_XML_DANGEROUS_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", flags=re.IGNORECASE)


def is_valid_identifier(value: str) -> bool:
    """Validate run_id / job_id format strictly."""
    return bool(_SAFE_ID_RE.fullmatch(value or ""))


def _is_public_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    # Unwrap IPv4-mapped IPv6 addresses (e.g. ::ffff:127.0.0.1)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def validate_public_url_syntax(url: str) -> str | None:
    """Synchronous static SSRF check: allows only public-looking http(s) URLs without credentials."""
    cleaned = (url or "").strip()
    if not cleaned or len(cleaned) > 2048:
        return None
    if any(ch in cleaned for ch in ("\x00", "\r", "\n")):
        return None

    try:
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in {"http", "https"}:
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        port = parsed.port
    except ValueError:
        return None

    if not host:
        return None
    if host in _BLOCKED_HOSTNAMES or any(host.endswith(suf) for suf in _BLOCKED_SUFFIXES):
        return None

    # Validate explicit port if provided
    if port is not None and port not in {80, 443, 8080, 8443}:
        return None

    # If hostname is a literal IP, verify it is strictly globally routable
    try:
        ipaddress.ip_address(host)
        if not _is_public_ip(host):
            return None
    except ValueError:
        pass

    return cleaned


def _resolve_public_host(hostname: str) -> tuple[str, ...]:
    """Resolve once and return only validated, unique addresses; reject mixed/private answers."""
    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except OSError:
        return ()
    addresses: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            return ()
        ip_str = sockaddr[0]
        if not _is_public_ip(ip_str):
            return ()
        if ip_str not in addresses:
            addresses.append(ip_str)
    return tuple(addresses)


async def resolve_public_url(url: str) -> tuple[str, tuple[str, ...]] | None:
    """Validate a public URL and return its validated IPs for a pinned connection."""
    cleaned = validate_public_url_syntax(url)
    if cleaned is None:
        return None
    hostname = (urlparse(cleaned).hostname or "").strip().lower().rstrip(".")
    try:
        ipaddress.ip_address(hostname)
        return (cleaned, (hostname,))
    except ValueError:
        addresses = await asyncio.to_thread(_resolve_public_host, hostname)
        return (cleaned, addresses) if addresses else None


async def validate_public_url_for_fetch(url: str) -> str | None:
    """Compatibility helper for callers requiring syntax and DNS validation only."""
    resolved = await resolve_public_url(url)
    return resolved[0] if resolved is not None else None


def is_safe_xml_payload(xml_text: str) -> bool:
    """Reject XML containing DOCTYPE or ENTITY declarations to block XXE & Billion Laughs DoS."""
    if not xml_text or len(xml_text.encode("utf-8", errors="ignore")) > MAX_FETCH_BYTES:
        return False
    return _XML_DANGEROUS_RE.search(xml_text) is None


def sanitize_untrusted_text(text: str, *, max_chars: int = 12000) -> str:
    """Strip invisible control/bidi characters from untrusted scraped web content."""
    if not text:
        return ""
    cleaned = _INVISIBLE_CONTROL_RE.sub("", text)
    return cleaned[:max_chars]


def wrap_untrusted_content(tag: str, text: str, *, max_chars: int = 6000) -> str:
    """Isolate untrusted external content in explicit XML data tags to mitigate prompt injection."""
    safe_tag = re.sub(r"[^a-z0-9_]", "", tag.lower()) or "untrusted_data"
    cleaned = sanitize_untrusted_text(text, max_chars=max_chars)
    # Neutralize any attempt inside the scraped page to close our data delimiter tag
    cleaned = re.sub(rf"</\s*{safe_tag}\s*>", f"[/{safe_tag}]", cleaned, flags=re.IGNORECASE)
    return f"<{safe_tag}>\n{cleaned}\n</{safe_tag}>"


def redact_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    """Scrub API keys, Bearer tokens, and configured secret values from error messages/logs."""
    if not text:
        return ""
    result = str(text)
    if extra_secrets:
        for secret in extra_secrets:
            s = (secret or "").strip()
            if len(s) >= 8:
                result = result.replace(s, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 1:
            result = pat.sub(r"\1[REDACTED]", result)
        else:
            result = pat.sub("[REDACTED]", result)
    return result


def restrict_file_permissions(path: Path) -> None:
    """Best-effort chmod 0600 on sensitive local files (e.g. SQLite DB, .env) on POSIX systems."""
    if os.name != "posix":
        return
    try:
        if path.is_file():
            os.chmod(path, 0o600)
    except OSError:
        pass
