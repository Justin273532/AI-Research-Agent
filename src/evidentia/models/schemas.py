"""Core Pydantic v2 data contracts shared across Engine, Storage, CLI, Evals, and GUI."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AuthorityTier(str, Enum):
    """Source epistemic credibility tier used to weight conflicting evidence."""

    PRIMARY_ACADEMIC = "primary_academic"     # arXiv, PubMed, peer-reviewed papers, RFCs
    OFFICIAL_PRIMARY = "official_primary"     # Official documentation, .gov/.edu, primary specs
    ESTABLISHED_MEDIA = "established_media"   # Wikipedia, major tech/science publications
    GENERAL_WEB = "general_web"               # Unclassified web articles and independent sites
    COMMUNITY_OPINION = "community_opinion"   # Hacker News, forums, personal blogs


AUTHORITY_WEIGHT: dict[AuthorityTier, float] = {
    AuthorityTier.PRIMARY_ACADEMIC: 1.0,
    AuthorityTier.OFFICIAL_PRIMARY: 0.9,
    AuthorityTier.ESTABLISHED_MEDIA: 0.7,
    AuthorityTier.GENERAL_WEB: 0.55,
    AuthorityTier.COMMUNITY_OPINION: 0.45,
}


DateProvenance = Literal["published", "modified", "created", "unknown"]


class SearchResult(BaseModel):
    """A single search hit returned by any search connector (Tavily, DDG, Wikipedia, arXiv, HN)."""

    title: str
    url: str
    snippet: str = ""
    provider: str
    published_date: str | None = None
    date_provenance: DateProvenance | None = None
    score: float = 0.0
    raw_content: str | None = None
    content_kind: Literal["full_page", "intro_extract", "search_snippet"] | None = None


class SourceDocument(BaseModel):
    """A retrieved, cleaned, and classified source stored in the research run."""

    source_id: str  # e.g., "S1", "S2"
    url: str
    title: str
    domain: str
    provider: str
    authority_tier: AuthorityTier
    published_date: str | None = None
    date_provenance: DateProvenance | None = None
    excerpt: str = ""
    full_text: str = ""
    from_cache: bool = False
    word_count: int = 0
    content_kind: Literal["full_page", "intro_extract", "search_snippet"] | None = None
    excerpt_kind: Literal["intro_extract", "search_snippet"] | None = None


class AtomicClaim(BaseModel):
    """A single self-contained factual assertion extracted from a source."""

    claim_id: str  # e.g., "C1", "C2"
    source_id: str
    statement: str
    verbatim_quote: str = ""
    quote_verified: bool = False
    published_date: str | None = None
    date_provenance: DateProvenance | None = None
    topic_cluster: str = "General"
    authority_tier: AuthorityTier = AuthorityTier.ESTABLISHED_MEDIA
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    # Human-readable reason when a claim could not be verified (empty when verified)
    verification_note: str = ""
    # Which saved source input verified this receipt ("full_text", "excerpt", "none"); None on legacy reports
    receipt_source: Literal["full_text", "excerpt", "none"] | None = None


class EdgeRelation(str, Enum):
    """Signed relationship between two atomic claims in the Evidence Graph."""

    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    SUPERSEDES = "supersedes"
    NUANCES = "nuances"


class EvidenceEdge(BaseModel):
    """Directed relationship connecting two atomic claims."""

    edge_id: str
    source_claim_id: str
    target_claim_id: str
    relation: EdgeRelation
    rationale: str = ""


class ConflictType(str, Enum):
    """Taxonomy explaining *why* two sources disagree."""

    TEMPORAL_SHIFT = "temporal_shift"         # Newer data supersedes older claim
    METHODOLOGY_DIFF = "methodology_diff"     # Different metrics, scopes, or benchmarks
    SOURCE_QUALITY_GAP = "source_quality_gap" # Secondary blog vs. primary study/spec
    UNRESOLVED_DEBATE = "unresolved_debate"   # Credible sources genuinely disagree


class ConflictDossier(BaseModel):
    """Structured report of a detected disagreement between sources."""

    conflict_id: str
    topic: str
    claim_a_ids: list[str]
    claim_b_ids: list[str]
    side_a_summary: str
    side_b_summary: str
    conflict_type: ConflictType
    explanation: str
    resolution_verdict: str | None = None
    tie_breaker_query: str | None = None
    resolved: bool = False


class EvidenceGraph(BaseModel):
    """Complete claim-level Evidence Graph for visualization and grounded synthesis."""

    claims: list[AtomicClaim] = Field(default_factory=list)
    edges: list[EvidenceEdge] = Field(default_factory=list)
    conflicts: list[ConflictDossier] = Field(default_factory=list)
    clusters: list[str] = Field(default_factory=list)


class ReportSection(BaseModel):
    """One section of the final research report with explicit source attribution."""

    section_id: str
    heading: str
    content_markdown: str
    source_ids: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)
    consensus_score: float = Field(default=1.0, ge=0.0, le=1.0)
    contested: bool = False


class ResearchStep(BaseModel):
    """Auditable trace record of one action taken by the research agent."""

    step_index: int
    timestamp: str = Field(default_factory=utc_now_iso)
    stage: str  # planner | search | extract | claims | skeptic | graph | synthesize
    action: str
    input_summary: str = ""
    output_summary: str = ""
    provider: str = ""
    cache_hit: bool = False
    duration_ms: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunMetrics(BaseModel):
    """Operational telemetry proving cache savings and LLM cost efficiency."""

    total_duration_ms: int = 0
    llm_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    search_queries_total: int = 0
    search_cache_hits: int = 0
    page_cache_hits: int = 0
    sources_collected: int = 0
    claims_extracted: int = 0
    claims_quote_verified: int = 0
    conflicts_detected: int = 0
    providers_used: list[str] = Field(default_factory=list)


class ResearchReport(BaseModel):
    """Complete output of a single EVIDENTIA research run."""

    run_id: str
    topic: str
    depth: str = "standard"
    created_at: str = Field(default_factory=utc_now_iso)
    executive_summary: str
    overall_consensus: float = Field(default=1.0, ge=0.0, le=1.0)
    sections: list[ReportSection] = Field(default_factory=list)
    sources: list[SourceDocument] = Field(default_factory=list)
    evidence_graph: EvidenceGraph = Field(default_factory=EvidenceGraph)
    steps: list[ResearchStep] = Field(default_factory=list)
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    markdown: str = ""
    is_demo_fixture: bool = False
    fixture_version: str | None = None
    fixture_as_of_date: str | None = None
    fixture_notice: str | None = None


# --- Evaluation Schemas ---


class BenchmarkCase(BaseModel):
    """A single known-answer question in the Golden Evaluation Benchmark Suite."""

    case_id: str
    question: str
    category: str
    expected_facts: list[str]
    forbidden_myths: list[str] = Field(default_factory=list)
    expect_contradiction: bool = False
    expected_conflict_topic: str | None = None
    ground_truth_version: str = "unversioned"
    as_of_date: str | None = None
    time_sensitive: bool = False
    review_policy: str = ""


class DeterministicEvalMetrics(BaseModel):
    """Zero-LLM programmatic quality checks on a generated report."""

    citation_integrity_rate: float = Field(ge=0.0, le=1.0)
    section_source_coverage: float = Field(ge=0.0, le=1.0)
    quote_verification_rate: float = Field(ge=0.0, le=1.0)
    invalid_citations: list[str] = Field(default_factory=list)
    uncited_sections: list[str] = Field(default_factory=list)


class CaseEvalResult(BaseModel):
    """Complete evaluation scorecard for one benchmark case."""

    case_id: str
    question: str
    run_id: str
    deterministic: DeterministicEvalMetrics
    fact_recall: float = Field(ge=0.0, le=1.0)
    matched_facts: list[str] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)
    myth_avoidance: float = Field(ge=0.0, le=1.0)
    triggered_myths: list[str] = Field(default_factory=list)
    contradiction_match: bool = True
    composite_score: float = Field(ge=0.0, le=100.0)
    judge_notes: str = ""
    benchmark_version: str | None = None
    as_of_date: str | None = None


class EvalSuiteReport(BaseModel):
    """Aggregated results across a benchmark suite run."""

    eval_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    suite_name: str = "default"
    benchmark_suite_version: str | None = None
    benchmark_as_of_date: str | None = None
    fixture_suite_version: str | None = None
    fixture_total_cases: int | None = None
    average_composite_score: float = 0.0
    average_fact_recall: float = 0.0
    average_citation_integrity: float = 0.0
    contradiction_accuracy: float = 0.0
    results: list[CaseEvalResult] = Field(default_factory=list)
