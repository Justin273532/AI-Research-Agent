"""Tests for Signed Evidence Graph authority-weighted consensus calculation."""

from __future__ import annotations

import json

from evidentia.engine.evidence_graph import (
    build_evidence_graph,
    compute_consensus_score,
    select_claims_for_context,
)
from evidentia.llm.base import BaseLLMProvider, LLMResponse
from evidentia.llm.router import LLMRouter
from evidentia.models.schemas import (
    AtomicClaim,
    AuthorityTier,
    ConflictDossier,
    ConflictType,
    EdgeRelation,
    EvidenceEdge,
    SourceDocument,
)


def _make_claim(cid: str, sid: str, tier: AuthorityTier) -> AtomicClaim:
    return AtomicClaim(
        claim_id=cid,
        source_id=sid,
        statement=f"Claim {cid}",
        verbatim_quote=f"Exact quote for claim {cid}",
        quote_verified=True,
        authority_tier=tier,
    )


def test_consensus_high_when_sources_support() -> None:
    claims = [
        _make_claim("C1", "S1", AuthorityTier.PRIMARY_ACADEMIC),
        _make_claim("C2", "S2", AuthorityTier.OFFICIAL_PRIMARY),
    ]
    edges = [
        EvidenceEdge(
            edge_id="E1",
            source_claim_id="C2",
            target_claim_id="C1",
            relation=EdgeRelation.SUPPORTS,
        )
    ]
    score = compute_consensus_score(claims, edges, conflicts=[])
    assert score >= 0.90


def test_unverified_support_and_reciprocal_edges_do_not_inflate_consensus() -> None:
    claims = [
        _make_claim("C1", "S1", AuthorityTier.PRIMARY_ACADEMIC),
        _make_claim("C2", "S2", AuthorityTier.PRIMARY_ACADEMIC),
        _make_claim("C3", "S3", AuthorityTier.PRIMARY_ACADEMIC),
    ]
    support = EvidenceEdge(edge_id="E1", source_claim_id="C1", target_claim_id="C2", relation=EdgeRelation.SUPPORTS)
    inverse = EvidenceEdge(edge_id="E2", source_claim_id="C2", target_claim_id="C1", relation=EdgeRelation.SUPPORTS)
    contrary = EvidenceEdge(edge_id="E3", source_claim_id="C1", target_claim_id="C3", relation=EdgeRelation.CONTRADICTS)
    assert compute_consensus_score(claims, [support, contrary], []) == compute_consensus_score(claims, [support, inverse, contrary], [])
    claims[0].quote_verified = claims[1].quote_verified = False
    assert compute_consensus_score(claims, [support], []) == compute_consensus_score(claims, [], [])


def test_consensus_drops_when_unresolved_contradiction_exists() -> None:
    claims = [
        _make_claim("C1", "S1", AuthorityTier.PRIMARY_ACADEMIC),
        _make_claim("C2", "S2", AuthorityTier.PRIMARY_ACADEMIC),
    ]
    edges = [
        EvidenceEdge(
            edge_id="E1",
            source_claim_id="C2",
            target_claim_id="C1",
            relation=EdgeRelation.CONTRADICTS,
        )
    ]
    conflicts = [
        ConflictDossier(
            conflict_id="K1",
            topic="Core Metric Disagreement",
            claim_a_ids=["C1"],
            claim_b_ids=["C2"],
            side_a_summary="Claim 1",
            side_b_summary="Claim 2",
            conflict_type=ConflictType.UNRESOLVED_DEBATE,
            explanation="Direct contradiction",
            resolved=False,
        )
    ]
    score = compute_consensus_score(claims, edges, conflicts)
    assert score < 0.45


def test_consensus_honest_baseline_and_section_edge_isolation() -> None:
    unverified_community = [
        AtomicClaim(
            claim_id="C1",
            source_id="S1",
            statement="Unverified rumor",
            verbatim_quote="",
            quote_verified=False,
            authority_tier=AuthorityTier.COMMUNITY_OPINION,
        )
    ]
    # Zero edges + unverified community claim must NOT inflate to 0.88
    assert compute_consensus_score(unverified_community, edges=[], conflicts=[]) < 0.65

    # Cross-section edge (C1 -> C99 where C99 is outside this section's claims) must not distort score
    sec_claims = [_make_claim("C1", "S1", AuthorityTier.PRIMARY_ACADEMIC)]
    external_contradiction = [
        EvidenceEdge(
            edge_id="E99",
            source_claim_id="C1",
            target_claim_id="C99",
            relation=EdgeRelation.CONTRADICTS,
        )
    ]
    score_without = compute_consensus_score(sec_claims, edges=[], conflicts=[])
    score_with_external = compute_consensus_score(sec_claims, edges=external_contradiction, conflicts=[])
    assert score_with_external == score_without


def test_select_claims_for_context_preserves_later_skeptic_sources() -> None:
    # 12 sources × 4 claims = 48 claims, with skeptic claims at the very end (S11, S12)
    claims: list[AtomicClaim] = []
    cid = 1
    for s_idx in range(1, 13):
        for _ in range(4):
            claims.append(_make_claim(f"C{cid}", f"S{s_idx}", AuthorityTier.ESTABLISHED_MEDIA))
            cid += 1

    selected = select_claims_for_context(claims, limit=24, required_claim_ids={"C48"})
    selected_sources = {c.source_id for c in selected}
    assert len(selected) == 24
    assert "S11" in selected_sources
    assert "S12" in selected_sources
    assert any(c.claim_id == "C48" for c in selected)


async def test_build_evidence_graph_rejects_same_source_and_duplicate_edges() -> None:
    class _GraphMock(BaseLLMProvider):
        name = "mock"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2):
            payload = {
                "edges": [
                    {"source_claim_id": "C1", "target_claim_id": "C2", "relation": "supports", "rationale": "same source!"},
                    {"source_claim_id": "C1", "target_claim_id": "C3", "relation": "supports", "rationale": "cross source"},
                    {"source_claim_id": "C1", "target_claim_id": "C3", "relation": "supports", "rationale": "duplicate"},
                    {"source_claim_id": "C3", "target_claim_id": "C1", "relation": "supports", "rationale": "reciprocal duplicate"},
                ],
                "conflicts": [
                    {"topic": "Same source", "claim_a_ids": ["C1"], "claim_b_ids": ["C2"],
                     "side_a_summary": "A", "side_b_summary": "B", "conflict_type": "unresolved_debate", "explanation": "No independent pair"},
                    {"topic": "Shared claim", "claim_a_ids": ["C1", "C3"], "claim_b_ids": ["C3"],
                     "side_a_summary": "A", "side_b_summary": "B", "conflict_type": "unresolved_debate", "explanation": "Same claim"},
                    {"topic": "Real disagreement", "claim_a_ids": ["C1", "C1"], "claim_b_ids": ["C3"],
                     "side_a_summary": "A", "side_b_summary": "B", "conflict_type": "unresolved_debate", "explanation": "Different sources"},
                ],
            }
            return LLMResponse(text=json.dumps(payload), provider=self.name, model=self.model)

    claims = [
        _make_claim("C1", "S1", AuthorityTier.PRIMARY_ACADEMIC),
        _make_claim("C2", "S1", AuthorityTier.PRIMARY_ACADEMIC),
        _make_claim("C3", "S2", AuthorityTier.OFFICIAL_PRIMARY),
    ]
    sources = [
        SourceDocument(source_id="S1", url="https://arxiv.org/1", title="P1", domain="arxiv.org", provider="arxiv", authority_tier=AuthorityTier.PRIMARY_ACADEMIC),
        SourceDocument(source_id="S2", url="https://docs.python.org/1", title="P2", domain="docs.python.org", provider="tavily", authority_tier=AuthorityTier.OFFICIAL_PRIMARY),
    ]
    router = LLMRouter(deep_providers=[_GraphMock()], min_interval_seconds=0.0, retry_base_delay=0.0)
    graph, _ = await build_evidence_graph(router, "Test", claims, sources)
    assert len(graph.edges) == 1
    assert graph.edges[0].source_claim_id == "C1"
    assert graph.edges[0].target_claim_id == "C3"
    assert len(graph.conflicts) == 1
    assert graph.conflicts[0].claim_a_ids == ["C1"]
    assert graph.conflicts[0].claim_b_ids == ["C3"]
