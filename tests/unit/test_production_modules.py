"""Agent graph, faithfulness judge, segmented runner, and circuit breaker."""

from __future__ import annotations

import json

import pytest

from raglab.conversation.agent import (
    AgentDeps,
    AgentState,
    build_agent_graph,
    merge_unique,
    route_after_evaluation,
    run_agent,
)
from raglab.evaluation.dataset import GoldenCase
from raglab.evaluation.faithfulness import Verdict, faithfulness, match_verdict
from raglab.evaluation.runner import evaluate_dataset
from raglab.generation.pipeline import RAGPipeline
from raglab.ingestion.indexer import index_paths
from raglab.ops.resilience import BreakerState, CircuitBreaker, CircuitOpenError, degrade
from raglab.providers.fakes import FakeChatModel, extractive_responder
from raglab.retrieval.dense import DenseRetriever

SCOPE = {"tenant_id": "default", "acl_groups": ["everyone"]}


def hit(i, text="t"):
    return {"id": i, "text": text}


def test_merge_unique_keeps_first_occurrence():
    assert [h["id"] for h in merge_unique([hit("a")], [hit("a"), hit("b")])] == ["a", "b"]
    assert merge_unique(None, [hit("x")]) == [hit("x")]


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"evidence_sufficient": True, "active_query": "q"}, "generate"),
        ({"active_query": ""}, "generate"),
        ({"active_query": "q", "iteration": 3, "max_iterations": 3}, "generate"),
        ({"active_query": "q", "deadline_ts": 0.0}, "generate"),
        ({"active_query": "q", "iteration": 1, "max_iterations": 3}, "continue"),
    ],
)
def test_every_exit_is_bounded(state: AgentState, expected):
    assert route_after_evaluation(state, now=lambda: 100.0) == expected


class OneHitRetriever:
    def __init__(self):
        self.queries = []

    def retrieve(self, query, k, filters=None):
        self.queries.append((query, filters))
        return [hit(f"c{len(self.queries)}", f"Fact {len(self.queries)} [1]")]


def scripted_llm(prompt: str) -> str:
    if prompt.startswith("Classify"):
        return "relational"
    if prompt.startswith("Rewrite"):
        return "who supplies acme"
    if prompt.startswith("Decide whether the evidence"):
        tried = prompt.split("QUERIES ALREADY TRIED", 1)[1]
        if "second hop" in tried:
            return json.dumps({"sufficient": True, "gaps": [], "next_query": ""})
        return json.dumps({"sufficient": False, "gaps": ["x"], "next_query": "second hop"})
    if prompt.startswith("Is every claim"):
        return "GROUNDED 0.9"
    return "Acme is supplied by Bolt [1]."


def test_agent_graph_runs_two_hops_on_the_routed_retriever():
    pytest.importorskip("langgraph")
    graph_retriever = OneHitRetriever()
    deps = AgentDeps(llm=scripted_llm, retrievers={"graph": graph_retriever})
    out = run_agent(build_agent_graph(deps), "Who supplies Acme?", SCOPE, thread_id="t1")
    assert out["selected_route"] == "graph" and len(out["evidence"]) == 2
    assert [f for _, f in graph_retriever.queries] == [SCOPE, SCOPE]
    assert out["terminated_by"] == "sufficient_evidence" and not out["needs_human"]


def test_faithfulness_parses_defensively():
    assert match_verdict("unsupported.") is Verdict.UNSUPPORTED  # not SUPPORTED
    replies = iter(['Sure! ["a", "b"]', "SUPPORTED", "Contradicted, sorry"])
    result = faithfulness("answer", "context", lambda p: next(replies))
    assert result.score == 0.5 and result.contradicted == 1
    assert faithfulness("x", "c", lambda p: "no json here").score is None
    replies = iter(['["a"]', "maybe?"])
    assert (
        faithfulness("x", "c", lambda p: next(replies)).reason == "all_verdicts_unparseable"
    )


def test_runner_reports_segments_and_abstention(corpus_dir, embedder, store):
    index_paths([corpus_dir], embedder, store, tenant_id="default", acl_groups=["everyone"])
    llm = FakeChatModel(responder=extractive_responder)
    pipeline = RAGPipeline(llm, DenseRetriever(embedder, store), min_score=0.25)
    cases = [
        GoldenCase(
            "a",
            "How long do I have to report water damage?",
            "60 days",
            ["water-damage-policy#Claim deadline"],
            query_class="factual",
        ),
        GoldenCase(
            "b",
            "Does Halden cover earthquakes in Portugal?",
            None,
            query_class="unanswerable",
        ),
    ]
    judge = lambda p: '["claim"]' if p.startswith("Break") else "SUPPORTED"
    report = evaluate_dataset(cases, pipeline, judge, SCOPE)
    assert report["factual"]["faithfulness"] == 1.0 and report["factual"]["hit_rate"] == 1.0
    assert report["unanswerable"]["correct_abstention"] == 1.0
    assert report["overall"]["n"] == 2


def test_breaker_trips_on_slow_calls_and_recovers():
    now = [0.0]
    breaker = CircuitBreaker(
        "llm",
        slow_call_ms=100,
        min_calls=2,
        reset_timeout_s=10,
        half_open_probes=1,
        clock=lambda: now[0],
    )

    def slow():
        now[0] += 0.2  # 200 ms
        return "ok"

    breaker.call(slow)
    breaker.call(slow)
    assert breaker.state is BreakerState.OPEN
    with pytest.raises(CircuitOpenError):
        breaker.call(lambda: "never runs")
    now[0] += 11
    assert breaker.call(lambda: "fast") == "fast" and breaker.state is BreakerState.CLOSED


def test_degradation_ladder_applies_rungs_in_order():
    base = {"rerank": True, "top_k": 8}
    assert degrade(base, 0) == base
    assert degrade(base, 2) == {"rerank": False, "top_k": 8, "ef_search": 40}
