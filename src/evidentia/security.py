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
import errno
import ipaddress
import logging
import os
from pathlib import Path
import re
import socket
import stat
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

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

ALLOWED_LOCAL_BIND_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
ALLOWED_LOCAL_REQUEST_HOSTS = ALLOWED_LOCAL_BIND_HOSTS

_MAX_HOST_HEADER_LEN = 255
_MAX_ORIGIN_HEADER_LEN = 255


def _parse_valid_port(port_str: str) -> int | None:
    if not port_str or len(port_str) > 5 or not port_str.isascii() or not port_str.isdigit():
        return None
    if port_str.startswith("0"):
        return None
    port = int(port_str)
    return port if 1 <= port <= 65535 else None


def _default_port_for_scheme(scheme: str) -> int | None:
    s = scheme.lower()
    if s == "http":
        return 80
    if s == "https":
        return 443
    return None


def normalize_local_bind_host(host: str) -> str | None:
    """Return a normalized local loopback bind host, or None if not allowed."""
    if not host or len(host) > _MAX_HOST_HEADER_LEN or any(ch in host for ch in ("\x00", "\r", "\n")):
        return None
    raw = host.strip().lower()
    if not raw or any(ch.isspace() for ch in raw):
        return None
    if raw.startswith("[") or raw.endswith("]"):
        if not (raw.startswith("[") and raw.endswith("]")):
            return None
        return "::1" if raw[1:-1] == "::1" else None
    return raw if raw in ALLOWED_LOCAL_BIND_HOSTS else None


def parse_allowed_local_host_and_port(host_header: str) -> tuple[str, int | None] | None:
    """Strictly parse a local-only HTTP Host/authority value into (host, explicit_port)."""
    if not host_header or len(host_header) > _MAX_HOST_HEADER_LEN:
        return None
    if any(ch in host_header for ch in ("\x00", "\r", "\n")):
        return None
    raw = host_header.strip().lower()
    if not raw:
        return None
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        return None
    if any(ch in raw for ch in ("/", "\\", "@", "?", "#", ",", ";")):
        return None

    if raw.startswith("["):
        end = raw.find("]")
        if end <= 1:
            return None
        host_part = raw[1:end]
        rest = raw[end + 1 :]
        if host_part != "::1":
            return None
        if rest:
            if not rest.startswith(":"):
                return None
            port = _parse_valid_port(rest[1:])
            if port is None:
                return None
            return host_part, port
        return host_part, None

    if "[" in raw or "]" in raw:
        return None

    if ":" in raw:
        host_part, port_part = raw.split(":", 1)
        port = _parse_valid_port(port_part)
        if port is None:
            return None
    else:
        host_part = raw
        port = None

    return (host_part, port) if host_part in ALLOWED_LOCAL_REQUEST_HOSTS else None


def parse_allowed_local_host_header(host_header: str) -> str | None:
    """Strictly validate an HTTP Host/authority value against the local-only allowlist."""
    parsed = parse_allowed_local_host_and_port(host_header)
    return parsed[0] if parsed is not None else None


def parse_allowed_local_origin(origin_header: str) -> tuple[str, str, int] | None:
    """Parse a strict http(s) local origin into (scheme, host, effective_port), or None."""
    if not origin_header or len(origin_header) > _MAX_ORIGIN_HEADER_LEN:
        return None
    if any(ch in origin_header for ch in ("\x00", "\r", "\n")):
        return None
    raw = origin_header.strip()
    if not raw or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        return None
    if any(ch in raw for ch in ("?", "#", ";", "\\", "@")):
        return None
    if "://" not in raw:
        return None
    scheme_raw, rest = raw.split("://", 1)
    scheme = scheme_raw.lower()
    default_port = _default_port_for_scheme(scheme)
    if default_port is None or not rest or "/" in rest:
        return None
    host_port = parse_allowed_local_host_and_port(rest)
    if host_port is None:
        return None
    host, explicit_port = host_port
    return scheme, host, (explicit_port if explicit_port is not None else default_port)


def is_allowed_local_origin(
    origin_header: str,
    *,
    request_scheme: str,
    request_host_header: str,
    allowed_dev_origins: frozenset[str] = frozenset(),
) -> bool:
    """Return True only if Origin matches the request's actual origin or an explicit dev origin."""
    parsed_origin = parse_allowed_local_origin(origin_header)
    if parsed_origin is None:
        return False

    req_scheme = (request_scheme or "").strip().lower()
    req_default_port = _default_port_for_scheme(req_scheme)
    req_host_port = parse_allowed_local_host_and_port(request_host_header)
    if req_default_port is not None and req_host_port is not None:
        req_host, req_explicit_port = req_host_port
        req_effective_port = req_explicit_port if req_explicit_port is not None else req_default_port
        if parsed_origin == (req_scheme, req_host, req_effective_port):
            return True

    for dev_origin in allowed_dev_origins:
        parsed_dev = parse_allowed_local_origin(dev_origin)
        if parsed_dev is not None and parsed_origin == parsed_dev:
            return True
    return False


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


_PRIVATE_DIR_MODE = 0o700
_PRIVATE_FILE_MODE = 0o600
_UNSAFE_POSIX_BITS = 0o077  # any group or other permission bits


def _is_posix_platform() -> bool:
    return os.name == "posix"


def is_posix_mode_too_permissive(mode: int) -> bool:
    """Return True if a POSIX mode grants any group or world permissions."""
    return bool(stat.S_IMODE(mode) & _UNSAFE_POSIX_BITS)


def prepare_private_directory(directory: Path) -> list[str]:
    """Create missing dedicated local directories with mode 0700 on POSIX without modifying existing parents.

    Returns non-destructive warning messages when a target directory remains group/world-accessible
    or when POSIX permission enforcement fails.
    """
    warnings: list[str] = []
    if not _is_posix_platform():
        directory.mkdir(parents=True, exist_ok=True)
        return warnings

    missing: list[Path] = []
    cursor = directory
    while not cursor.exists() and not cursor.is_symlink():
        missing.append(cursor)
        parent = cursor.parent
        if parent == cursor:
            break
        cursor = parent

    for path in reversed(missing):
        try:
            os.mkdir(path, _PRIVATE_DIR_MODE)
        except FileExistsError:
            continue
        try:
            os.chmod(path, _PRIVATE_DIR_MODE)
        except OSError as exc:
            msg = f"Could not enforce 0o700 permissions on newly created directory {path}: {exc}"
            logger.warning(msg)
            warnings.append(msg)

    try:
        st = os.stat(directory)
        if stat.S_ISDIR(st.st_mode) and is_posix_mode_too_permissive(st.st_mode):
            actual = oct(stat.S_IMODE(st.st_mode))
            msg = (
                f"Local data directory {directory} has permissive permissions ({actual}); "
                "consider restricting it to 0o700 or setting EVIDENTIA_DB_PATH to a private directory."
            )
            logger.warning(msg)
            warnings.append(msg)
    except OSError:
        pass

    return warnings


def reject_symlink_path(path: Path, *, label: str = "database file") -> None:
    """Raise PermissionError if path is a symbolic link."""
    if path.is_symlink():
        raise PermissionError(f"Refusing to use symlink for {label}: {path}")


def _fchmod_and_verify_regular_fd(fd: int, path: Path) -> None:
    """Verify an already-open descriptor refers to a regular file, fchmod 0600, and fail closed."""
    st_before = os.fstat(fd)
    if not stat.S_ISREG(st_before.st_mode):
        raise PermissionError(f"Refusing to use non-regular file for sensitive local data: {path}")

    try:
        os.fchmod(fd, _PRIVATE_FILE_MODE)
    except OSError as exc:
        actual = oct(stat.S_IMODE(st_before.st_mode))
        raise PermissionError(
            f"Could not enforce 0o600 permissions on {path} (current mode {actual}): {exc}"
        ) from exc

    st_after = os.fstat(fd)
    if is_posix_mode_too_permissive(st_after.st_mode):
        actual = oct(stat.S_IMODE(st_after.st_mode))
        raise PermissionError(
            f"Sensitive local file {path} still has permissive permissions ({actual}) after fchmod."
        )


def create_private_file_if_missing(path: Path) -> list[str]:
    """Ensure a local file exists without following symlinks and enforce mode 0600 on POSIX.

    Raises PermissionError if `path` is a symlink or if 0600 cannot be enforced on POSIX,
    and propagates unexpected OSError from `os.open` so callers never fall back silently.
    """
    reject_symlink_path(path)
    if not _is_posix_platform():
        return []

    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, _PRIVATE_FILE_MODE)
    except FileExistsError:
        return restrict_file_permissions(path, missing_ok=False)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"Refusing to use symlink for database file: {path}") from exc
        raise

    try:
        _fchmod_and_verify_regular_fd(fd, path)
    finally:
        os.close(fd)
    return []


def restrict_file_permissions(path: Path, *, missing_ok: bool = True) -> list[str]:
    """Enforce mode 0600 on a sensitive local regular file via descriptor-based fchmod on POSIX.

    Uses O_NOFOLLOW + fstat(S_ISREG) + fchmod(fd, 0o600) to avoid path-swap chmod races,
    and fails closed (raises PermissionError) if permissions cannot be restricted on POSIX.
    """
    reject_symlink_path(path, label="sensitive local file")
    if not _is_posix_platform():
        return []

    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, open_flags)
    except FileNotFoundError:
        if missing_ok:
            return []
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"Refusing to use symlink for sensitive local file: {path}") from exc
        # Under an extreme restrictive umask (e.g. 0777), SQLite may create a 0000 sidecar
        # that is non-permissive but owner-unreadable until 0600 is restored.
        if exc.errno == errno.EACCES:
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode):
                raise PermissionError(f"Refusing to use symlink for sensitive local file: {path}") from exc
            if (
                stat.S_ISREG(st.st_mode)
                and (stat.S_IMODE(st.st_mode) & 0o400) == 0
                and not is_posix_mode_too_permissive(st.st_mode)
            ):
                try:
                    os.chmod(path, _PRIVATE_FILE_MODE)
                    fd = os.open(path, open_flags)
                except OSError as retry_exc:
                    raise PermissionError(
                        f"Could not enforce 0o600 permissions on {path}: {retry_exc}"
                    ) from retry_exc
            else:
                raise PermissionError(f"Could not open {path} to enforce 0o600 permissions: {exc}") from exc
        else:
            raise PermissionError(f"Could not open {path} to enforce 0o600 permissions: {exc}") from exc

    try:
        _fchmod_and_verify_regular_fd(fd, path)
    finally:
        os.close(fd)
    return []
