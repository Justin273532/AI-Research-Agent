"""Search provider interfaces and source authority classification."""

from __future__ import annotations

from abc import ABC, abstractmethod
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

OFFICIAL_PREFIXES = (
    "docs.",
    "developer.",
    "documentation.",
    "spec.",
    "standards.",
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


def is_safe_http_url(url: str) -> bool:
    """Ensure a URL is a public http/https URL without credentials or internal/private targets."""
    return validate_public_url_syntax(url) is not None


def _matches_domain(domain: str, candidates: tuple[str, ...]) -> bool:
    return any(domain == d or domain.endswith(f".{d}") for d in candidates)


def extract_domain(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host or "unknown"


def classify_authority_tier(url: str, provider: str = "") -> AuthorityTier:
    """Assign a transparent epistemic credibility tier based on domain & source type."""
    domain = extract_domain(url)
    provider_l = provider.lower()

    if provider_l == "arxiv" or _matches_domain(domain, ACADEMIC_DOMAINS):
        return AuthorityTier.PRIMARY_ACADEMIC

    if (
        domain.endswith(".gov")
        or domain.endswith(".edu")
        or any(domain.startswith(prefix) for prefix in OFFICIAL_PREFIXES)
        or _matches_domain(domain, OFFICIAL_DOMAINS)
    ):
        return AuthorityTier.OFFICIAL_PRIMARY

    if provider_l == "hackernews" or _matches_domain(domain, COMMUNITY_DOMAINS):
        return AuthorityTier.COMMUNITY_OPINION

    if provider_l == "wikipedia" or _matches_domain(domain, ESTABLISHED_DOMAINS):
        return AuthorityTier.ESTABLISHED_MEDIA

    return AuthorityTier.GENERAL_WEB


class BaseSearchConnector(ABC):
    """Unified interface for all web and specialist search engines."""

    name: str

    @abstractmethod
    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        """Run a search query and return normalized SearchResult items."""
