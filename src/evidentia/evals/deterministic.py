"""Tier 1 Deterministic Evaluators ($0 cost, 0 LLM calls).

These programmatic checks verify structural trustworthiness before any LLM judge runs:
1. Citation Integrity Rate: Are all inline [S#] citations backed by real retrieved sources?
2. Section Source Coverage: Does every report section explicitly declare its sources?
3. Quote Verification Rate: What % of extracted claims passed verbatim receipt matching?
"""

from __future__ import annotations

import re

from evidentia.models.schemas import DeterministicEvalMetrics, ResearchReport

CITATION_PATTERN = re.compile(r"\[(S\d+)\]")


def evaluate_deterministic(report: ResearchReport) -> DeterministicEvalMetrics:
    """Compute objective, reproducible trust metrics with zero LLM calls."""
    valid_source_ids = {s.source_id for s in report.sources}

    # 1. Check all inline [S#] citations across executive summary + sections
    all_text = report.executive_summary + "\n" + "\n".join(s.content_markdown for s in report.sections)
    found_citations = CITATION_PATTERN.findall(all_text)
    invalid_citations = sorted({cid for cid in found_citations if cid not in valid_source_ids})

    if found_citations:
        valid_count = sum(1 for cid in found_citations if cid in valid_source_ids)
        citation_integrity = valid_count / len(found_citations)
    else:
        # Absence of citations is not positive evidence of citation integrity.
        citation_integrity = 0.0

    # 2. Check per-section source coverage
    uncited_sections: list[str] = []
    if report.sections:
        for sec in report.sections:
            valid_sec_sources = [sid for sid in sec.source_ids if sid in valid_source_ids]
            if not valid_sec_sources:
                uncited_sections.append(sec.heading)
        section_coverage = (len(report.sections) - len(uncited_sections)) / len(report.sections)
    else:
        section_coverage = 0.0

    # 3. Quote verification rate from deterministic receipt verifier
    total_claims = len(report.evidence_graph.claims)
    if total_claims > 0:
        verified_claims = sum(1 for c in report.evidence_graph.claims if c.quote_verified)
        quote_rate = verified_claims / total_claims
    else:
        quote_rate = 0.0

    return DeterministicEvalMetrics(
        citation_integrity_rate=round(citation_integrity, 3),
        section_source_coverage=round(section_coverage, 3),
        quote_verification_rate=round(quote_rate, 3),
        invalid_citations=invalid_citations,
        uncited_sections=uncited_sections,
    )
