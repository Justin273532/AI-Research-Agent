"""Search provider interfaces and source authority classification."""

from __future__ import annotations

from abc import ABC, abstractmethod
import ipaddress
import re
from urllib.parse import urlparse

from evidentia.models.schemas import AuthorityTier, SearchResult
from evidentia.security import validate_public_url_syntax

ACADEMIC_DOMAINS = (
    "arxiv.org",
    "pubmed.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "nature.com",
    "science.org",
    "ieee.org",
    "acm.org",
    "springer.com",
    "sciencedirect.com",
    "semanticscholar.org",
    "doi.org",
    "pnas.org",
    "thelancet.com",
    "nejm.org",
    "rfc-editor.org",
)

OFFICIAL_DOMAINS = (
    "who.int",
    "cdc.gov",
    "nih.gov",
    "nasa.gov",
    "nist.gov",
    "w3.org",
    "ietf.org",
    "python.org",
    "peps.python.org",
    "docs.github.com",
)

ESTABLISHED_DOMAINS = (
    "wikipedia.org",
    "britannica.com",
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "economist.com",
    "ft.com",
    "nytimes.com",
    "theguardian.com",
    "arstechnica.com",
    "wired.com",
    "techcrunch.com",
    "spectrum.ieee.org",
)

COMMUNITY_DOMAINS = (
    "news.ycombinator.com",
    "reddit.com",
    "medium.com",
    "substack.com",
    "dev.to",
    "hashnode.com",
    "quora.com",
    "stackoverflow.com",
    "x.com",
    "twitter.com",
    "github.com",
)


# Common two-label public suffixes used to group subdomains under one registrable site
# for independence/diversity accounting without conflating distinct organizations under e.g. `.co.uk` or `.ac.uk`.
_MULTI_PART_PUBLIC_SUFFIXES: frozenset[str] = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk", "nhs.uk", "police.uk", "mod.uk", "sch.uk", "me.uk", "net.uk",
    "com.au", "net.au", "org.au", "edu.au", "gov.au",
    "co.jp", "ne.jp", "or.jp", "go.jp", "ac.jp", "ed.jp", "gr.jp",
    "co.nz", "org.nz", "govt.nz", "ac.nz", "net.nz",
    "co.in", "org.in", "gov.in", "ac.in", "edu.in", "nic.in", "net.in",
    "com.br", "org.br", "gov.br", "edu.br", "net.br",
    "com.cn", "org.cn", "gov.cn", "edu.cn", "ac.cn", "net.cn",
    "com.sg", "org.sg", "gov.sg", "edu.sg",
    "co.kr", "or.kr", "go.kr", "ac.kr",
    "co.za", "org.za", "gov.za", "ac.za",
    "com.mx", "org.mx", "gob.mx", "edu.mx",
    "com.tw", "org.tw", "gov.tw", "edu.tw",
    "com.hk", "org.hk", "gov.hk", "edu.hk",
    "co.id", "or.id", "go.id", "ac.id", "sch.id", "web.id",
    "com.ph", "org.ph", "net.ph", "gov.ph", "edu.ph",
    "com.tr", "org.tr", "gov.tr", "edu.tr",
    "com.ar", "org.ar", "gov.ar", "edu.ar",
    "com.pl", "org.pl", "gov.pl", "edu.pl",
    "co.il", "org.il", "gov.il", "ac.il",
    "gc.ca", "europa.eu",
})

_DOMAIN_TIER_ENTRIES: tuple[tuple[str, AuthorityTier], ...] = (
    *((d, AuthorityTier.PRIMARY_ACADEMIC) for d in ACADEMIC_DOMAINS),
    *((d, AuthorityTier.OFFICIAL_PRIMARY) for d in OFFICIAL_DOMAINS),
    *((d, AuthorityTier.ESTABLISHED_MEDIA) for d in ESTABLISHED_DOMAINS),
    *((d, AuthorityTier.COMMUNITY_OPINION) for d in COMMUNITY_DOMAINS),
)

_INVALID_HOST_CHARS_RE = re.compile(r"[\s\x00-\x1f\x7f/\\@]")


def is_safe_http_url(url: str) -> bool:
    """Ensure a URL is a public http/https URL without credentials or internal/private targets."""
    return validate_public_url_syntax(url) is not None


def _matches_domain(domain: str, candidates: tuple[str, ...]) -> bool:
    return any(domain == d or domain.endswith(f".{d}") for d in candidates)


def _to_ascii_idna(host: str) -> str | None:
    """Convert non-ASCII hostname using UTS #46 IDNA (matching WHATWG URL / browsers)."""
    try:
        import idna  # type: ignore

        return idna.encode(host, uts46=True).decode("ascii").lower()
    except ImportError:
        try:
            return host.encode("idna").decode("ascii").lower()
        except UnicodeError:
            return None
    except Exception:
        return None


def normalize_hostname(url_or_host: str) -> str:
    """Extract a normalized lowercase hostname without port, userinfo, or trailing FQDN dot.

    IPv6 literals are returned in canonical RFC 5952 compressed form without brackets, and
    non-ASCII hostnames are normalized via UTS #46 IDNA for parity with WHATWG URL parsing.
    Does NOT alter resource-identity cache keys (handled separately by `canonicalize_url`).
    """
    raw = (url_or_host or "").strip()
    if not raw:
        return "unknown"
    has_scheme = "://" in raw
    target = raw
    if not has_scheme:
        # Bare unbracketed IPv6 literal (e.g. `2001:db8::1`) must be bracketed before urlparse.
        if ":" in raw and not raw.startswith("[") and raw.count(":") >= 2:
            target = f"http://[{raw}]"
        else:
            target = f"http://{raw}"
    try:
        parsed = urlparse(target)
        if has_scheme and parsed.scheme.lower() not in {"http", "https"}:
            return "unknown"
        port = parsed.port
        if port is not None and not (1 <= port <= 65535):
            return "unknown"
        host = parsed.hostname
    except ValueError:
        return "unknown"
    if not host:
        return "unknown"
    host = host.strip().lower()
    if _INVALID_HOST_CHARS_RE.search(host):
        return "unknown"
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass
    if not host.isascii():
        converted = _to_ascii_idna(host)
        if not converted:
            return "unknown"
        host = converted
    if host.endswith("."):
        host = host[:-1]
    if not host or host.startswith(".") or host.endswith(".") or ".." in host:
        return "unknown"
    return host


def extract_domain(url: str) -> str:
    """Return the normalized display/classification hostname for `url` (without port or leading `www.`)."""
    host = normalize_hostname(url)
    if host == "unknown":
        return "unknown"
    if host.startswith("www.") and host.count(".") >= 2:
        host = host[4:]
    return host or "unknown"


def extract_site_key(url_or_host: str) -> str:
    """Return a registrable-site grouping key for domain diversity & independence accounting.

    Distinct subdomains of the same site (e.g. `blog.example.com` and `docs.example.com`,
    or `news.bbc.co.uk` and `www.bbc.co.uk`) map to the same site key so arbitrary subdomains
    or explicit ports are not counted as independent sources.
    """
    host = extract_domain(url_or_host)
    if host == "unknown":
        return "unknown"
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    labels = host.split(".")
    if len(labels) <= 2:
        return host
    last_two = ".".join(labels[-2:])
    if last_two in _MULTI_PART_PUBLIC_SUFFIXES:
        return ".".join(labels[-3:])
    return last_two


def classify_authority_tier(url: str, provider: str = "") -> AuthorityTier:
    """Assign a transparent epistemic credibility tier from the normalized source hostname.

    Classification uses the actual linked resource's normalized hostname (case-insensitive,
    port/userinfo/trailing-dot/www stripped) rather than blindly inheriting the discovery
    connector's tier. Established, academic, and official sources discovered through community
    connectors retain their source tier, while community-hosted URLs remain `COMMUNITY_OPINION`.
    Most-specific domain entries take precedence (e.g. `docs.github.com` over `github.com`,
    `spectrum.ieee.org` over `ieee.org`). Arbitrary prefixes (`docs.*`, `developer.*`) are never
    auto-trusted as official.
    """
    domain = extract_domain(url)
    if domain == "unknown":
        return AuthorityTier.GENERAL_WEB

    best_tier: AuthorityTier | None = None
    best_len = -1
    for candidate, tier in _DOMAIN_TIER_ENTRIES:
        if domain == candidate or domain.endswith(f".{candidate}"):
            if len(candidate) > best_len:
                best_len = len(candidate)
                best_tier = tier

    if best_tier is not None:
        return best_tier

    if domain.endswith(".gov") or domain.endswith(".edu"):
        return AuthorityTier.OFFICIAL_PRIMARY

    return AuthorityTier.GENERAL_WEB


class BaseSearchConnector(ABC):
    """Unified interface for all web and specialist search engines."""

    name: str

    @abstractmethod
    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        """Run a search query and return normalized SearchResult items."""
