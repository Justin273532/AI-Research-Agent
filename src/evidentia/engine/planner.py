"""Stage 1: Research Planner — decomposes a broad topic into orthogonal sub-queries."""

from __future__ import annotations

from pydantic import BaseModel, Field

from evidentia.engine.context import current_date_line
from evidentia.llm.base import LLMResponse, TaskRole
from evidentia.llm.router import LLMRouter


class PlannedQuery(BaseModel):
    query: str = Field(description="Concise search query optimized for search engines")
    angle: str = Field(description="What distinct aspect this query investigates")
    connectors: list[str] = Field(
        default_factory=lambda: ["web"],
        description="Subset of ['web', 'wikipedia', 'arxiv', 'hackernews']",
    )


class ResearchPlan(BaseModel):
    topic_summary: str
    queries: list[PlannedQuery]
    target_clusters: list[str] = Field(
        default_factory=list,
        description="3-5 logical section themes expected in the final report",
    )


DEPTH_QUERY_COUNT = {
    "quick": 3,
    "standard": 4,
    "deep": 5,
}


async def create_research_plan(
    router: LLMRouter,
    topic: str,
    depth: str = "standard",
) -> tuple[ResearchPlan, LLMResponse]:
    """Generate a structured multi-angle, multi-source search plan."""
    num_queries = DEPTH_QUERY_COUNT.get(depth, 4)

    system_prompt = (
        "You are a senior investigative research planner. "
        "Decompose the user's research topic into orthogonal, non-overlapping search queries "
        "that cover core facts, quantitative data/benchmarks, recent developments, and potential trade-offs. "
        "For each query, pick 1-2 connectors from: 'web', 'wikipedia', 'arxiv', 'hackernews'. "
        "Use 'arxiv' for scientific/technical/AI topics, 'wikipedia' for foundational context, "
        "'hackernews' for real-world developer/industry debates, and 'web' for broad current coverage.\n"
        f"{current_date_line()} When the topic is time-sensitive, include the current or most recent year "
        "in at least one query so fresh sources are found."
    )
    user_prompt = (
        f"Research Topic: {topic}\n"
        f"Target number of queries: {num_queries}\n"
        "Create a focused, high-signal research plan."
    )

    plan, resp = await router.generate_structured(
        role=TaskRole.FAST_EXTRACT,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=ResearchPlan,
        temperature=0.2,
    )

    # Guardrail: normalize connector names and cap count
    valid = {"web", "wikipedia", "arxiv", "hackernews"}
    cleaned_queries: list[PlannedQuery] = []
    for q in plan.queries[:num_queries]:
        conns = [c.lower() for c in q.connectors if c.lower() in valid] or ["web"]
        cleaned_queries.append(PlannedQuery(query=q.query.strip(), angle=q.angle.strip(), connectors=conns))
    if not cleaned_queries:
        cleaned_queries = [PlannedQuery(query=topic, angle="Core overview", connectors=["web", "wikipedia"])]

    plan.queries = cleaned_queries
    return plan, resp
