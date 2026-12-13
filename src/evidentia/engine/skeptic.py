"""Stage 4: Adversarial 'Red-Team Skeptic' — actively hunts for counter-evidence & caveats.

Mainstream research bots suffer from confirmation bias. The Skeptic inspects our initial
claims and intentionally constructs counter-queries (criticisms, failed replications, newer
updates, opposing benchmarks) so disagreements are discovered rather than ignored.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from evidentia.engine.evidence_graph import select_claims_for_context
from evidentia.engine.context import current_date_line
from evidentia.llm.base import LLMResponse, TaskRole
from evidentia.llm.router import LLMRouter
from evidentia.models.schemas import AtomicClaim


class SkepticQuery(BaseModel):
    query: str = Field(description="Targeted adversarial search query to stress-test a claim")
    target_claim_ids: list[str] = Field(default_factory=list)
    hypothesis: str = Field(description="What contradiction, outdated fact, or limitation this tests")
    connectors: list[str] = Field(default_factory=lambda: ["web", "hackernews"])


class SkepticPlan(BaseModel):
    vulnerabilities_noticed: str
    counter_queries: list[SkepticQuery] = Field(default_factory=list)


async def generate_skeptic_queries(
    router: LLMRouter,
    topic: str,
    initial_claims: list[AtomicClaim],
    *,
    max_queries: int = 2,
) -> tuple[SkepticPlan, LLMResponse | None]:
    """Generate adversarial counter-queries designed to surface disagreements and edge cases."""
    if not initial_claims:
        return SkepticPlan(vulnerabilities_noticed="No initial claims to challenge.", counter_queries=[]), None

    selected_claims = select_claims_for_context(initial_claims, limit=30)
    claim_lines = "\n".join(
        f"- [{c.claim_id} | {c.source_id} | {c.authority_tier.value} | {c.published_date or 'n/a'}]: {c.statement}"
        for c in selected_claims
    )

    system_prompt = (
        "You are an Adversarial Red-Team Skeptic inside an investigative research engine. "
        "Your job is to defeat confirmation bias. Inspect the initial claims collected so far and "
        f"propose up to {max_queries} sharp counter-queries designed to find:\n"
        "- Opposing studies, benchmarks, or criticisms\n"
        "- Newer developments that might supersede older figures\n"
        "- Real-world failure modes, hidden caveats, or methodology disputes\n"
        "For connectors, choose 1-2 from: 'web', 'arxiv', 'hackernews'.\n"
        f"{current_date_line()}"
    )
    user_prompt = (
        f"Research Topic: {topic}\n\n"
        f"Initial Claims Collected:\n{claim_lines}\n\n"
        "Generate targeted counter-queries to stress-test these claims."
    )

    plan, resp = await router.generate_structured(
        role=TaskRole.FAST_EXTRACT,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=SkepticPlan,
        temperature=0.25,
    )

    valid = {"web", "wikipedia", "arxiv", "hackernews"}
    cleaned: list[SkepticQuery] = []
    for item in plan.counter_queries[:max_queries]:
        conns = [c.lower() for c in item.connectors if c.lower() in valid] or ["web"]
        cleaned.append(
            SkepticQuery(
                query=item.query.strip(),
                target_claim_ids=item.target_claim_ids,
                hypothesis=item.hypothesis.strip(),
                connectors=conns,
            )
        )
    plan.counter_queries = cleaned
    return plan, resp
