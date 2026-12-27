"""End-to-end mocked pipeline test + FastAPI server verification (0 network / $0 cost)."""

from __future__ import annotations

import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from evidentia.api.server import app as fastapi_app
from evidentia.config import Settings
from evidentia.engine.pipeline import ResearchPipeline
from evidentia.llm.base import BaseLLMProvider, LLMResponse
from evidentia.llm.router import LLMRouter
from evidentia.models.schemas import SearchResult
from evidentia.retrieval.base import BaseSearchConnector
from evidentia.retrieval.manager import RetrievalManager
from evidentia.storage.cache import ResearchCache
from evidentia.storage.database import Database
from evidentia.storage.trace_store import TraceStore


class MockLLMProvider(BaseLLMProvider):
    """Deterministic mock LLM returning valid Pydantic JSON for every pipeline stage."""

    name = "mock-llm"
    model = "mock-v1"

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> LLMResponse:
        if "investigative research planner" in system_prompt.lower():
            payload = {
                "topic_summary": "CAP theorem trade-offs",
                "queries": [
                    {"query": "CAP theorem distributed systems", "angle": "Core definition", "connectors": ["web", "wikipedia"]}
                ],
                "target_clusters": ["Core Definition", "Real-World Nuance"],
            }
        elif "atomic fact-extraction engine" in system_prompt.lower():
            if "S1" in user_prompt:
                payload = {
                    "claims": [
                        {
                            "statement": "CAP stands for Consistency, Availability, and Partition Tolerance.",
                            "verbatim_quote": "CAP theorem states a distributed data store can provide at most two of Consistency, Availability, and Partition Tolerance.",
                            "topic_cluster": "Core Definition",
                            "confidence": 0.95,
                        }
                    ]
                }
            else:
                payload = {
                    "claims": [
                        {
                            "statement": "Practitioners criticize simplified 'pick two' framing because partitions are unavoidable.",
                            "verbatim_quote": "Because network partitions are unavoidable in real clusters, pure CA distributed systems do not exist.",
                            "topic_cluster": "Real-World Nuance",
                            "confidence": 0.9,
                        }
                    ]
                }
        elif "red-team skeptic" in system_prompt.lower():
            payload = {
                "vulnerabilities_noticed": "Simplified 'pick two of three' rule is often misquoted.",
                "counter_queries": [
                    {
                        "query": "CAP theorem pick two misconception critique",
                        "target_claim_ids": ["C1"],
                        "hypothesis": "Test whether pure CA systems exist in practice.",
                        "connectors": ["hackernews"],
                    }
                ],
            }
        elif "evidence graph & contradiction arbiter" in system_prompt.lower():
            payload = {
                "edges": [
                    {
                        "source_claim_id": "C2",
                        "target_claim_id": "C1",
                        "relation": "nuances",
                        "rationale": "Clarifies that partition tolerance cannot be opted out of.",
                    }
                ],
                "conflicts": [
                    {
                        "topic": "Simplified 'Pick 2 of 3' Framing vs. Unavoidable Network Partitions",
                        "claim_a_ids": ["C1"],
                        "claim_b_ids": ["C2"],
                        "side_a_summary": "Textbooks summarize CAP as choosing any two of C, A, and P.",
                        "side_b_summary": "Practitioners emphasize P is mandatory, leaving only CP vs. AP during partitions.",
                        "conflict_type": "methodology_diff",
                        "explanation": "Theoretical taxonomy vs. real-world unreliable network constraints.",
                        "resolution_verdict": "During partitions, systems choose between C and A; pure CA does not exist on distributed networks.",
                        "resolved": True,
                    }
                ],
            }
        else:
            payload = {
                "executive_summary": "The CAP theorem defines the trade-off between Consistency and Availability during partitions [S1][S2].",
                "sections": [
                    {
                        "heading": "Core Definition & Partition Reality",
                        "content_markdown": "CAP covers Consistency, Availability, and Partition Tolerance [S1], and real distributed clusters cannot opt out of partitions [S2].",
                        "source_ids": ["S1", "S2"],
                        "claim_ids": ["C1", "C2"],
                    }
                ],
            }

        return LLMResponse(
            text=json.dumps(payload),
            provider=self.name,
            model=self.model,
            input_tokens=120,
            output_tokens=60,
            latency_ms=5,
        )


class MockSearchConnector(BaseSearchConnector):
    def __init__(self, name: str, results: list[SearchResult]) -> None:
        self.name = name
        self._results = results
        self.calls = 0

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        self.calls += 1
        return self._results[:max_results]


async def test_full_pipeline_and_sqlite_caching(tmp_path: Path) -> None:
    db = Database(tmp_path / "evidentia_test.db")
    cache = ResearchCache(db, ttl_hours=24)
    trace_store = TraceStore(db)
    settings = Settings(evidentia_db_path=str(tmp_path / "evidentia_test.db"))

    mock_llm = MockLLMProvider()
    router = LLMRouter(fast_providers=[mock_llm], deep_providers=[mock_llm], min_interval_seconds=0.0)

    web_conn = MockSearchConnector(
        "duckduckgo",
        [
            SearchResult(
                title="CAP Theorem — Wikipedia",
                url="https://en.wikipedia.org/wiki/CAP_theorem",
                snippet="CAP theorem overview.",
                provider="wikipedia",
                raw_content="CAP theorem states a distributed data store can provide at most two of Consistency, Availability, and Partition Tolerance. Additional context fills out the article cleanly so extraction succeeds without network.",
            )
        ],
    )
    hn_conn = MockSearchConnector(
        "hackernews",
        [
            SearchResult(
                title="Please stop calling databases CP or AP",
                url="https://news.ycombinator.com/item?id=999999",
                snippet="Partition critique.",
                provider="hackernews",
                raw_content="Because network partitions are unavoidable in real clusters, pure CA distributed systems do not exist. Engineers must reason about latency and partial failures under PACELC instead.",
            )
        ],
    )
    retrieval = RetrievalManager(
        cache=cache,
        connectors={"duckduckgo": web_conn, "wikipedia": web_conn, "hackernews": hn_conn},
    )
    pipeline = ResearchPipeline(
        settings=settings,
        router=router,
        retrieval=retrieval,
        trace_store=trace_store,
    )

    # Run 1: Live fetches
    report1 = await pipeline.run("What is the CAP theorem?", depth="quick", use_cache=True)
    assert len(report1.sources) == 2
    assert report1.metrics.claims_quote_verified == 2
    assert len(report1.evidence_graph.conflicts) == 1
    assert report1.metrics.search_cache_hits == 0

    # Verify persisted trace is inspectable offline
    loaded = trace_store.get_report(report1.run_id)
    assert loaded is not None
    assert len(loaded.steps) == len(report1.steps)

    # Run 2: Identical query should hit BOTH search cache and page cache (0 new connector calls!)
    prev_web_calls = web_conn.calls
    prev_hn_calls = hn_conn.calls
    report2 = await pipeline.run("What is the CAP theorem?", depth="quick", use_cache=True)
    assert web_conn.calls == prev_web_calls
    assert hn_conn.calls == prev_hn_calls
    assert report2.metrics.search_cache_hits >= 2
    assert report2.metrics.page_cache_hits >= 2


def test_fastapi_endpoints_smoke(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("EVIDENTIA_DB_PATH", str(tmp_path / "api_test.db"))
    client = TestClient(fastapi_app, base_url="http://127.0.0.1:8000")

    ui = client.get("/")
    assert ui.status_code == 200
    assert "EVIDENTIA" in ui.text

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    seeded = client.post("/api/demo/seed")
    assert seeded.status_code == 200
    run_id = seeded.json()["run_id"]

    runs = client.get("/api/runs")
    assert runs.status_code == 200
    assert any(r["run_id"] == run_id for r in runs.json())

    fetched = client.get(f"/api/runs/{run_id}")
    assert fetched.status_code == 200
    assert len(fetched.json()["evidence_graph"]["conflicts"]) == 1

    benches = client.get("/api/benchmarks")
    assert benches.status_code == 200
    assert len(benches.json()) >= 5

    missing_job = client.get("/api/evals/jobs/nonexistent")
    assert missing_job.status_code == 404


@pytest.mark.parametrize(
    "source_cap, tie_breaker_fails, omit_prior_conflict",
    [(10, False, False), (2, False, False), (10, True, False), (10, False, True)],
)
async def test_stage6_tie_breaker_and_inline_citation_reconciliation(
    tmp_path: Path, source_cap: int, tie_breaker_fails: bool, omit_prior_conflict: bool
) -> None:
    """Verify unresolved conflicts trigger Stage 6 tie-breaker, log steps, pass prior conflicts,
    and reconcile inline [S#] citations into sec.source_ids."""
    db = Database(tmp_path / "tb_test.db")
    cache = ResearchCache(db, ttl_hours=24)
    trace_store = TraceStore(db)
    settings = Settings(evidentia_db_path=str(tmp_path / "tb_test.db"), evidentia_max_sources=source_cap)

    graph_prompts: list[str] = []

    class _TieBreakerLLM(BaseLLMProvider):
        name = "mock-tb"
        model = "v1"

        async def generate(self, system_prompt, user_prompt, *, json_mode=False, temperature=0.2):
            sp = system_prompt.lower()
            if "investigative research planner" in sp:
                payload = {
                    "topic_summary": "Solid state timelines",
                    "queries": [{"query": "solid state battery timeline", "angle": "Timeline", "connectors": ["web"]}],
                    "target_clusters": ["Timeline"],
                }
            elif "atomic fact-extraction engine" in sp:
                if "S1" in user_prompt:
                    payload = {
                        "claims": [{
                            "statement": "Automaker roadmap targets 2027 pilot rollout.",
                            "verbatim_quote": "Automaker roadmap targets 2027 pilot rollout for flagship vehicles.",
                            "topic_cluster": "Timeline",
                            "confidence": 0.9,
                        }]
                    }
                elif "S2" in user_prompt:
                    payload = {
                        "claims": [{
                            "statement": "Analysts project mass parity no earlier than 2030.",
                            "verbatim_quote": "Analysts project mass parity no earlier than 2030 due to cost.",
                            "topic_cluster": "Timeline",
                            "confidence": 0.9,
                        }]
                    }
                elif tie_breaker_fails:
                    payload = {"claims": []}
                else:
                    payload = {
                        "claims": [{
                            "statement": "2027 is limited pilot while 2030 is mass-market parity.",
                            "verbatim_quote": "2027 is limited pilot while 2030 is mass-market parity in industry filings.",
                            "topic_cluster": "Timeline",
                            "confidence": 0.95,
                        }]
                    }
            elif "evidence graph & contradiction arbiter" in sp:
                graph_prompts.append(user_prompt)
                if "PREVIOUSLY DETECTED CONFLICTS" not in user_prompt:
                    payload = {
                        "edges": [{"source_claim_id": "C1", "target_claim_id": "C2", "relation": "contradicts", "rationale": "2027 vs 2030"}],
                        "conflicts": [{
                            "topic": "2027 vs 2030 timeline",
                            "claim_a_ids": ["C1"],
                            "claim_b_ids": ["C2"],
                            "side_a_summary": "2027 rollout",
                            "side_b_summary": "2030 rollout",
                            "conflict_type": "methodology_diff",
                            "explanation": "Unclear milestone definition",
                            "tie_breaker_query": "solid state 2027 pilot vs 2030 mass parity",
                            "resolved": False,
                        }],
                    }
                else:
                    payload = {
                        "edges": [
                            {"source_claim_id": "C1", "target_claim_id": "C2", "relation": "contradicts", "rationale": "2027 vs 2030"},
                            {"source_claim_id": "C3", "target_claim_id": "C1", "relation": "nuances", "rationale": "Clarifies pilot vs mass"},
                        ],
                        "conflicts": [{
                            "topic": "2027 vs 2030 timeline",
                            "claim_a_ids": ["C1"],
                            "claim_b_ids": ["C2"],
                            "side_a_summary": "2027 pilot",
                            "side_b_summary": "2030 mass parity",
                            "conflict_type": "methodology_diff",
                            "explanation": "Different milestones",
                            "resolution_verdict": "Pilot in 2027, mass parity in 2030.",
                            "resolved": True,
                        }],
                    }
                    if omit_prior_conflict:
                        payload["conflicts"] = []
            else:
                # Deliberately omit S2 from source_ids even though [S2] is cited inline!
                payload = {
                    "executive_summary": "Pilot in 2027 [S1], mass parity in 2030 [S2][S3].",
                    "sections": [{
                        "heading": "Timeline Reconciliation",
                        "content_markdown": "Roadmaps target 2027 [S1], analysts expect 2030 [S2], filings reconcile both [S3].",
                        "source_ids": ["S1"],
                        "claim_ids": ["C1", "C3"],
                    }, {
                        "heading": "Unsupported section",
                        "content_markdown": "No verified claims.",
                        "source_ids": [],
                        "claim_ids": ["C99"],
                    }],
                }
            return LLMResponse(text=json.dumps(payload), provider=self.name, model=self.model)

    class _DynamicSearch(BaseSearchConnector):
        def __init__(self, name: str) -> None:
            self.name = name

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            if "pilot vs 2030" in query:
                return [
                    SearchResult(
                        title="Primary Filing Tie-Breaker",
                        url="https://arxiv.org/abs/2601.12345",
                        snippet="Pilot vs mass parity.",
                        provider=self.name,
                        raw_content="2027 is limited pilot while 2030 is mass-market parity in industry filings. " * 4,
                    )
                ]
            return [
                SearchResult(
                    title="Roadmap",
                    url="https://docs.automaker.example/roadmap",
                    snippet="2027 pilot.",
                    provider=self.name,
                    raw_content="Automaker roadmap targets 2027 pilot rollout for flagship vehicles. " * 4,
                ),
                SearchResult(
                    title="Analyst Report",
                    url="https://reuters.com/ev-batteries",
                    snippet="2030 mass parity.",
                    provider=self.name,
                    raw_content="Analysts project mass parity no earlier than 2030 due to cost. " * 4,
                ),
                SearchResult(
                    title="Malicious Link",
                    url="javascript:alert(1)",
                    snippet="Should be ignored.",
                    provider=self.name,
                    raw_content="Ignored unsafe link " * 10,
                ),
            ]

    router = LLMRouter(fast_providers=[_TieBreakerLLM()], deep_providers=[_TieBreakerLLM()], min_interval_seconds=0.0, retry_base_delay=0.0)
    retrieval = RetrievalManager(
        cache=cache,
        connectors={"duckduckgo": _DynamicSearch("duckduckgo"), "arxiv": _DynamicSearch("arxiv")},
    )
    pipeline = ResearchPipeline(settings=settings, router=router, retrieval=retrieval, trace_store=trace_store)

    report = await pipeline.run("Solid state battery timeline", depth="standard", enable_skeptic=False)
    # Unsafe javascript: URL must have been filtered out
    assert all(s.url.startswith("http") for s in report.sources)
    assert len(report.sources) <= source_cap
    assert report.sections[1].claim_ids == []
    assert report.sections[1].consensus_score == 0.0
    actions = [st.action for st in report.steps]
    if source_cap == 2:
        assert len(report.sources) == 2
        assert len(graph_prompts) == 1
        assert report.evidence_graph.conflicts[0].resolved is False
        assert "Extract tie-breaker claims" not in actions
        assert report.sections[0].source_ids == ["S1", "S2"]
    elif tie_breaker_fails:
        assert len(report.sources) == 3
        assert len(graph_prompts) == 1
        assert report.evidence_graph.conflicts[0].resolved is False
        assert "Extract tie-breaker claims" in actions
        assert "Re-arbitrate Evidence Graph with tie-breakers" not in actions
    else:
        assert len(report.sources) == 3
        assert len(graph_prompts) == 2
        assert "PREVIOUSLY DETECTED CONFLICTS" in graph_prompts[1]
        assert "\n<untrusted_claims>\n- K1" in graph_prompts[1]
        assert report.evidence_graph.conflicts[0].resolved is (not omit_prior_conflict)
        assert "Extract tie-breaker claims" in actions
        assert "Re-arbitrate Evidence Graph with tie-breakers" in actions
        assert report.sections[0].source_ids == ["S1", "S2", "S3"]


async def test_pipeline_does_not_synthesize_without_claims(tmp_path: Path) -> None:
    class EmptySearch(BaseSearchConnector):
        name = "duckduckgo"

        async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
            return []

    db = Database(tmp_path / "empty.db")
    settings = Settings(evidentia_db_path=str(tmp_path / "empty.db"))
    router = LLMRouter(fast_providers=[MockLLMProvider()], deep_providers=[MockLLMProvider()], min_interval_seconds=0.0, retry_base_delay=0.0)
    retrieval = RetrievalManager(cache=ResearchCache(db), connectors={"duckduckgo": EmptySearch()})
    pipeline = ResearchPipeline(settings=settings, router=router, retrieval=retrieval, trace_store=TraceStore(db))
    with pytest.raises(RuntimeError, match="Insufficient evidence"):
        await pipeline.run("No sources", depth="quick", enable_skeptic=False)
    assert router.call_count == 1  # planner only, not writer
