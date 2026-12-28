"""Realistic pre-built demo investigation so users can explore the 3-Pane GUI before adding API keys."""

from __future__ import annotations

from evidentia.engine.synthesizer import render_report_markdown
from evidentia.models.schemas import (
    AtomicClaim,
    AuthorityTier,
    ConflictDossier,
    ConflictType,
    EdgeRelation,
    EvidenceEdge,
    EvidenceGraph,
    ReportSection,
    ResearchReport,
    ResearchStep,
    RunMetrics,
    SourceDocument,
)


def build_demo_report() -> ResearchReport:
    """Create a rich, realistic sample run showcasing citations, quote receipts, and a real conflict."""
    sources = [
        SourceDocument(
            source_id="S1",
            url="https://arxiv.org/abs/2409.00001",
            title="[arXiv] Interfacial Stability & Scaling Limits in Sulfide Solid-State Electrolytes",
            domain="arxiv.org",
            provider="arxiv",
            authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
            published_date="2025-11-14",
            date_provenance="published",
            excerpt="Sulfide solid-state cells reach 400 Wh/kg in lab prototypes, yet dendrite growth and stack-pressure manufacturing costs delay mass-market automotive rollout.",
            full_text=(
                "Sulfide solid-state electrolytes have demonstrated cell-level energy densities exceeding "
                "400 Wh/kg in controlled laboratory prototypes. However, lithium dendrite propagation at "
                "high current densities and the requirement for external stack pressure remain primary "
                "manufacturing barriers. Our techno-economic model projects competitive mass-market "
                "automotive cost parity is unlikely before 2028-2030."
            ),
            from_cache=False,
            word_count=58,
        ),
        SourceDocument(
            source_id="S2",
            url="https://global.toyota/en/newsroom/corporate/solid-state-roadmap",
            title="Automaker Solid-State Battery Commercialization Roadmap Update",
            domain="global.toyota",
            provider="tavily",
            authority_tier=AuthorityTier.OFFICIAL_PRIMARY,
            published_date="2026-03-22",
            date_provenance="published",
            excerpt="Pilot production lines target limited-volume all-solid-state EV deployment in 2027-2028 with 10-minute fast charging.",
            full_text=(
                "Following breakthroughs in cathode-electrolyte coating durability, pilot production lines "
                "are on schedule to deliver limited-volume all-solid-state electric vehicles in 2027-2028 "
                "targeting 1,000 km range and 10-minute fast charging from 10% to 80%."
            ),
            from_cache=True,
            word_count=39,
        ),
        SourceDocument(
            source_id="S3",
            url="https://arstechnica.com/cars/semi-solid-vs-all-solid-state-ev-batteries/",
            title="Semi-Solid vs. True All-Solid-State EV Batteries: Decoding Marketing Claims",
            domain="arstechnica.com",
            provider="duckduckgo",
            authority_tier=AuthorityTier.ESTABLISHED_MEDIA,
            published_date="2026-05-09",
            date_provenance="published",
            excerpt="Several EVs marketed as 'solid-state' in 2025-2026 actually use semi-solid gel electrolytes containing 5-10% liquid.",
            full_text=(
                "Several consumer EVs marketed in 2025 and 2026 as featuring solid-state packs actually "
                "rely on semi-solid or hybrid gel electrolytes containing 5% to 10% liquid electrolyte. "
                "True all-solid-state batteries remain confined to pilot fleets and high-cost prototypes."
            ),
            from_cache=False,
            word_count=41,
        ),
        SourceDocument(
            source_id="S4",
            url="https://news.ycombinator.com/item?id=44102938",
            title="HN Discussion: Battery Engineers Debate Solid-State vs. LFP/Silicon-Anode Economics",
            domain="news.ycombinator.com",
            provider="hackernews",
            authority_tier=AuthorityTier.COMMUNITY_OPINION,
            published_date="2026-06-18",
            date_provenance="created",
            excerpt="Practitioners note LFP and silicon-anode lithium-ion packs have dropped below $75/kWh, raising the commercial bar for solid-state.",
            full_text=(
                "While solid-state chemistry solves thermal runaway risks, modern LFP and silicon-anode "
                "lithium-ion cells have already dropped below $75/kWh at pack scale with 12-minute charging, "
                "making it economically difficult for first-gen solid-state lines to compete outside luxury trims."
            ),
            from_cache=True,
            word_count=40,
        ),
    ]

    claims = [
        AtomicClaim(
            claim_id="C1",
            source_id="S1",
            statement="Laboratory sulfide solid-state battery cells have exceeded 400 Wh/kg energy density.",
            verbatim_quote="Sulfide solid-state electrolytes have demonstrated cell-level energy densities exceeding 400 Wh/kg in controlled laboratory prototypes.",
            quote_verified=True,
            receipt_source="full_text",
            published_date="2025-11-14",
            date_provenance="published",
            topic_cluster="Performance & Physics",
            authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
            confidence=0.95,
        ),
        AtomicClaim(
            claim_id="C2",
            source_id="S1",
            statement="Dendrite growth and stack-pressure manufacturing costs make mass-market automotive cost parity unlikely before 2028-2030.",
            verbatim_quote="Our techno-economic model projects competitive mass-market automotive cost parity is unlikely before 2028-2030.",
            quote_verified=True,
            receipt_source="full_text",
            published_date="2025-11-14",
            date_provenance="published",
            topic_cluster="Commercialization Timeline",
            authority_tier=AuthorityTier.PRIMARY_ACADEMIC,
            confidence=0.92,
        ),
        AtomicClaim(
            claim_id="C3",
            source_id="S2",
            statement="Automaker pilot lines target limited-volume all-solid-state EV launches in 2027-2028 with 10-minute fast charging.",
            verbatim_quote="pilot production lines are on schedule to deliver limited-volume all-solid-state electric vehicles in 2027-2028 targeting 1,000 km range and 10-minute fast charging",
            quote_verified=True,
            receipt_source="full_text",
            published_date="2026-03-22",
            date_provenance="published",
            topic_cluster="Commercialization Timeline",
            authority_tier=AuthorityTier.OFFICIAL_PRIMARY,
            confidence=0.88,
        ),
        AtomicClaim(
            claim_id="C4",
            source_id="S3",
            statement="Consumer EVs marketed as 'solid-state' in 2025-2026 largely use semi-solid gel electrolytes with 5-10% liquid, not true all-solid-state cells.",
            verbatim_quote="Several consumer EVs marketed in 2025 and 2026 as featuring solid-state packs actually rely on semi-solid or hybrid gel electrolytes containing 5% to 10% liquid electrolyte.",
            quote_verified=True,
            receipt_source="full_text",
            published_date="2026-05-09",
            date_provenance="published",
            topic_cluster="Market Reality",
            authority_tier=AuthorityTier.ESTABLISHED_MEDIA,
            confidence=0.9,
        ),
        AtomicClaim(
            claim_id="C5",
            source_id="S4",
            statement="Falling LFP and silicon-anode lithium-ion costs (<$75/kWh) raise the economic hurdle for first-generation solid-state batteries outside luxury EVs.",
            verbatim_quote="modern LFP and silicon-anode lithium-ion cells have already dropped below $75/kWh at pack scale with 12-minute charging",
            quote_verified=True,
            receipt_source="full_text",
            published_date="2026-06-18",
            date_provenance="created",
            topic_cluster="Economic Competition",
            authority_tier=AuthorityTier.COMMUNITY_OPINION,
            confidence=0.82,
        ),
    ]

    edges = [
        EvidenceEdge(
            edge_id="E1",
            source_claim_id="C2",
            target_claim_id="C3",
            relation=EdgeRelation.CONTRADICTS,
            rationale="Academic cost models push mass-market viability to 2028-2030, whereas automaker roadmaps emphasize 2027-2028 limited pilot deployment.",
        ),
        EvidenceEdge(
            edge_id="E2",
            source_claim_id="C4",
            target_claim_id="C2",
            relation=EdgeRelation.SUPPORTS,
            rationale="Confirms true all-solid-state cells are not yet in mass consumer production; current models are semi-solid hybrids.",
        ),
        EvidenceEdge(
            edge_id="E3",
            source_claim_id="C5",
            target_claim_id="C2",
            relation=EdgeRelation.NUANCES,
            rationale="Adds economic context: even if solid-state scales technically, incumbent LFP/silicon-anode cells are rapidly improving on cost and charging speed.",
        ),
    ]

    conflicts = [
        ConflictDossier(
            conflict_id="K1",
            topic="All-Solid-State EV Commercialization Timeline (2027 Pilot vs. 2028-2030 Mass Parity)",
            claim_a_ids=["C3"],
            claim_b_ids=["C2", "C4"],
            side_a_summary="Automaker official roadmaps project pilot-line all-solid-state EVs in 2027-2028 with 10-minute fast charging.",
            side_b_summary="Peer-reviewed techno-economic models and technical reporting indicate mass-market cost parity is unlikely before 2028-2030, and 2025-2026 'solid-state' cars are actually semi-solid hybrids.",
            conflict_type=ConflictType.METHODOLOGY_DIFF,
            explanation="Sources measure different milestones: automaker announcements refer to low-volume flagship pilot runs, whereas academic models measure mass-market cost parity against LFP packs.",
            resolution_verdict="Both can coexist: limited luxury pilot vehicles may arrive around 2027-2028, while affordable mass-market all-solid-state EVs remain a 2028-2030+ milestone.",
            tie_breaker_query="all-solid-state battery pilot production vs mass market cost parity 2026",
            resolved=True,
        )
    ]

    graph = EvidenceGraph(
        claims=claims,
        edges=edges,
        conflicts=conflicts,
        clusters=["Performance & Physics", "Commercialization Timeline", "Market Reality", "Economic Competition"],
    )

    sections = [
        ReportSection(
            section_id="SEC1",
            heading="Technical Breakthroughs vs. Semi-Solid Reality",
            content_markdown=(
                "Sulfide-based all-solid-state laboratory cells have surpassed **400 Wh/kg** energy density [S1], "
                "validating the fundamental physics promise of higher range and reduced thermal runaway risk. "
                "However, independent technical audits show that consumer vehicles marketed as 'solid-state' "
                "in 2025–2026 actually rely on **semi-solid gel electrolytes** containing 5–10% liquid [S3]."
            ),
            source_ids=["S1", "S3"],
            claim_ids=["C1", "C4"],
            consensus_score=0.92,
            contested=False,
        ),
        ReportSection(
            section_id="SEC2",
            heading="Commercialization Timeline & Manufacturing Bottlenecks",
            content_markdown=(
                "Sources diverge on how close true all-solid-state packs are to everyday drivers. "
                "Automaker pilot programs target **limited-volume launches in 2027–2028** with 10-minute fast charging [S2]. "
                "In contrast, peer-reviewed manufacturing models highlight persistent lithium dendrite propagation "
                "and stack-pressure tooling costs, projecting **mass-market cost parity no earlier than 2028–2030** [S1]."
            ),
            source_ids=["S1", "S2", "S3"],
            claim_ids=["C2", "C3", "C4"],
            consensus_score=0.68,
            contested=True,
        ),
        ReportSection(
            section_id="SEC3",
            heading="The Moving Target: Incumbent LFP & Silicon-Anode Competition",
            content_markdown=(
                "Red-Team Skeptic searches on engineering forums surfaced an under-reported economic risk: "
                "incumbent LFP and silicon-anode lithium-ion packs have already fallen **below $75/kWh** with "
                "12-minute charging [S4]. This raises the commercial hurdle, likely confining early all-solid-state "
                "packs to premium flagship trims until manufacturing yields mature [S1][S4]."
            ),
            source_ids=["S1", "S4"],
            claim_ids=["C2", "C5"],
            consensus_score=0.84,
            contested=False,
        ),
    ]

    steps = [
        ResearchStep(
            step_index=1,
            stage="planner",
            action="Decompose research plan",
            input_summary="Are solid-state EV batteries commercially viable in 2026?",
            output_summary="4 queries across 4 themes (arxiv, web, hackernews)",
            provider="gemini-lite:gemini-2.5-flash-lite",
            cache_hit=False,
            duration_ms=420,
        ),
        ResearchStep(
            step_index=2,
            stage="search",
            action="Search [arxiv]",
            input_summary="sulfide solid state battery dendrite cost scaling",
            output_summary="3 hits",
            provider="arxiv",
            cache_hit=False,
            duration_ms=610,
        ),
        ResearchStep(
            step_index=3,
            stage="search",
            action="Search [tavily]",
            input_summary="automaker solid-state EV battery commercialization roadmap 2026",
            output_summary="3 hits",
            provider="tavily",
            cache_hit=True,
            duration_ms=8,
        ),
        ResearchStep(
            step_index=4,
            stage="claims",
            action="Decompose atomic claims",
            input_summary="4 source documents",
            output_summary="5 claims extracted (5 verbatim quotes verified)",
            provider="groq:llama-3.3-70b-versatile",
            cache_hit=False,
            duration_ms=790,
        ),
        ResearchStep(
            step_index=5,
            stage="skeptic",
            action="Counter-search [hackernews]",
            input_summary="solid state battery vs LFP silicon anode economics criticism",
            output_summary="2 counter-hits (surfaced <$75/kWh LFP benchmark)",
            provider="hackernews",
            cache_hit=True,
            duration_ms=6,
        ),
        ResearchStep(
            step_index=6,
            stage="graph",
            action="Build Evidence Graph & detect conflicts",
            input_summary="5 claims across 4 sources",
            output_summary="3 edges, 1 source disagreement detected (methodology_diff)",
            provider="gemini-flash:gemini-2.5-flash",
            cache_hit=False,
            duration_ms=940,
        ),
        ResearchStep(
            step_index=7,
            stage="synthesize",
            action="Compile grounded report",
            input_summary="5 claims, 1 conflict",
            output_summary="3 sections compiled (consensus=76%)",
            provider="gemini-flash:gemini-2.5-flash",
            cache_hit=False,
            duration_ms=1120,
        ),
    ]

    report = ResearchReport(
        run_id="demo_solid_state_2026",
        topic="Are solid-state EV batteries commercially viable in 2026?",
        depth="standard",
        executive_summary=(
            "True all-solid-state EV batteries are **not yet commercially mass-produced** for everyday consumers in 2026 [S1][S3]. "
            "While lab prototypes exceed 400 Wh/kg [S1] and automakers target low-volume flagship pilots in 2027–2028 [S2], "
            "current 'solid-state' cars on the road use semi-solid gel hybrids [S3], and plummeting LFP/silicon-anode costs (<$75/kWh) "
            "push affordable mass-market parity toward 2028–2030+ [S1][S4]."
        ),
        overall_consensus=0.76,
        sections=sections,
        sources=sources,
        evidence_graph=graph,
        steps=steps,
        metrics=RunMetrics(
            total_duration_ms=3894,
            llm_calls=4,
            total_input_tokens=4820,
            total_output_tokens=1640,
            search_queries_total=4,
            search_cache_hits=2,
            page_cache_hits=2,
            sources_collected=4,
            claims_extracted=5,
            claims_quote_verified=5,
            conflicts_detected=1,
            providers_used=["gemini-flash:gemini-2.5-flash", "groq:llama-3.3-70b-versatile"],
        ),
    )
    report.markdown = render_report_markdown(report)
    return report
