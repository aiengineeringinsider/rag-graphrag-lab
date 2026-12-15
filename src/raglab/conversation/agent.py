"""Agentic GraphRAG as a bounded LangGraph workflow (Chapter 15).

Every node makes a real decision, and two bounds guard every cycle: an
iteration counter in state, which protects answer quality, and a recursion
limit in the run configuration, which protects the process. Both are needed:
the counter can be bypassed by a routing bug, and the recursion limit raises
an exception rather than returning an answer.

Dependencies arrive in ``AgentDeps``; nothing here names a vendor.
"""

from __future__ import annotations

import json
import logging
import operator
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Annotated, Any, Literal, TypedDict

from raglab.advanced.corrective import QueryKind, classify_kind
from raglab.context.builder import build_context
from raglab.core.optional import optional_import, require
from raglab.core.protocols import PromptFn, Retriever
from raglab.core.types import Hit
from raglab.generation.pipeline import RAG_SYSTEM_PROMPT
from raglab.generation.validate import validate_citations

lg_graph = optional_import("langgraph.graph")
lg_memory = optional_import("langgraph.checkpoint.memory")

logger = logging.getLogger(__name__)

Route = Literal["vector", "graph", "hybrid"]
ROUTE_BY_KIND: dict[QueryKind, Route] = {
    QueryKind.FACTUAL: "vector",
    QueryKind.CONCEPTUAL: "vector",
    QueryKind.RELATIONAL: "graph",
    QueryKind.COMPARATIVE: "hybrid",
    QueryKind.AGGREGATE: "hybrid",
}
HOP_K = 8
EVIDENCE_SHOWN = 12
NO_EVIDENCE = "I could not find supporting information for that question."


# region book: ch15-agent-state
def merge_unique(left: list[Hit] | None, right: list[Hit] | None) -> list[Hit]:
    """Accumulate evidence across hops without duplicating chunks.

    A plain ``operator.add`` reducer would keep the same chunk once per hop,
    which inflates the context and biases the generator toward whichever
    chunk happened to be retrieved twice.
    """
    left, right = left or [], right or []
    seen = {hit["id"] for hit in left}
    return left + [hit for hit in right if hit["id"] not in seen]


class AgentState(TypedDict, total=False):
    # Inputs, written once
    question: str
    filters: dict[str, Any]  # tenant and ACL scope from the verified principal
    deadline_ts: float
    # Routing decisions, last write wins
    query_kind: str
    active_query: str
    selected_route: Route
    # Accumulated across hops, each with an explicit reducer
    evidence: Annotated[list[Hit], merge_unique]
    entities: Annotated[list[str], operator.add]
    reasoning: Annotated[list[str], operator.add]
    hop_queries: Annotated[list[str], operator.add]
    # Loop control, never accumulated
    iteration: int
    max_iterations: int
    evidence_sufficient: bool
    coverage_gaps: list[str]
    # Outputs
    answer: str
    citation_coverage: float
    confidence: float
    terminated_by: str  # why the graph stopped, for tracing
    needs_human: bool


# endregion


@dataclass(frozen=True)
class AgentDeps:
    """What the nodes need. Retrievers are keyed by route name."""

    llm: PromptFn
    retrievers: Mapping[str, Retriever]
    extract_entities: Callable[[str], list[str]] = field(default=lambda _q: [])
    confidence_floor: float = 0.6


EVALUATE_PROMPT = """Decide whether the evidence can answer the question.
Return JSON with exactly these keys:
  sufficient  - true or false
  gaps        - array of specific missing facts, empty when sufficient
  next_query  - a NEW search query targeting the largest gap, or ""

RULES
1. sufficient is true only if every part of the question is covered.
2. next_query must differ substantially from the queries already tried.
3. Do not answer the question. Only judge the evidence.

QUESTION
{question}

QUERIES ALREADY TRIED
{tried}

EVIDENCE
{evidence}

JSON"""

REWRITE_PROMPT = """Rewrite the question as a search query.
RULES
1. Expand abbreviations and add domain vocabulary.
2. Preserve every entity name exactly.
3. Output the query only.

QUESTION: {question}
QUERY:"""

VERIFY_PROMPT = """Is every claim in the answer supported by the evidence?
Reply with one word, GROUNDED or UNGROUNDED, then a confidence from 0.0 to 1.0.
Example: GROUNDED 0.85

EVIDENCE
{context}

ANSWER
{answer}

VERDICT:"""


def classify_node(state: AgentState, deps: AgentDeps) -> AgentState:
    """Choose the retrieval route before spending anything on retrieval."""
    kind = classify_kind(state["question"], deps.llm)
    route = ROUTE_BY_KIND[kind]
    return {
        "query_kind": kind.value,
        "selected_route": route,
        "active_query": state["question"],
        "reasoning": [f"classified as {kind.value}, routing to {route}"],
    }


def rewrite_node(state: AgentState, deps: AgentDeps) -> AgentState:
    """Expand the question into a retrievable form, once, at the start."""
    question = state.get("active_query") or state["question"]
    rewritten = deps.llm(REWRITE_PROMPT.format(question=question)).strip()
    if not rewritten or len(rewritten) > 4 * len(question) + 80:
        return {"active_query": question, "reasoning": ["rewrite rejected as degenerate"]}
    return {"active_query": rewritten, "reasoning": [f"rewrote to {rewritten!r}"]}


def entities_node(state: AgentState, deps: AgentDeps) -> AgentState:
    """Find graph anchors for the current query."""
    mentions = deps.extract_entities(state.get("active_query") or state["question"])
    return {"entities": mentions, "reasoning": [f"entities: {mentions or 'none'}"]}


def retrieve_node(state: AgentState, deps: AgentDeps, route: Route) -> AgentState:
    """Run one retrieval hop with the retriever bound to this route."""
    query = state.get("active_query") or state["question"]
    retriever = deps.retrievers.get(route)
    if retriever is None:
        return {"reasoning": [f"{route}: no retriever configured"]}
    results = retriever.retrieve(query, HOP_K, state.get("filters"))
    return {
        "evidence": results,
        "reasoning": [f"{route} retrieved {len(results)} results for {query!r}"],
    }


def evaluate_node(state: AgentState, deps: AgentDeps) -> AgentState:
    """Grade the evidence and propose a genuinely new query.

    This is where agency lives. The next query must differ from every query
    already tried, or the cycle repeats a deterministic retrieval and burns
    the budget.
    """
    evidence = state.get("evidence", [])
    tried = [*state.get("hop_queries", []), state["question"]]
    if not evidence:
        return {
            "evidence_sufficient": False,
            "coverage_gaps": ["no evidence retrieved"],
            "reasoning": ["evaluate: zero evidence"],
        }
    rendered = "\n\n".join(
        f"[{i}] {hit['text'][:600]}" for i, hit in enumerate(evidence[:EVIDENCE_SHOWN], 1)
    )
    raw = deps.llm(
        EVALUATE_PROMPT.format(
            question=state["question"],
            tried="\n".join(f"- {q}" for q in tried),
            evidence=rendered,
        )
    )
    try:
        verdict = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    except json.JSONDecodeError:
        # A judge failure must not trap the graph in a loop: proceed, and let
        # verification catch an unsupported answer.
        logger.warning("agent.evaluate_parse_failed", extra={"raw": raw[:120]})
        return {"evidence_sufficient": True, "reasoning": ["evaluate: unparseable"]}
    sufficient = bool(verdict.get("sufficient"))
    next_query = str(verdict.get("next_query", "")).strip()
    if next_query.lower() in {q.lower() for q in tried}:
        next_query, sufficient = "", True  # nothing new to try
    gaps = [str(g) for g in verdict.get("gaps", [])]
    return {
        "evidence_sufficient": sufficient,
        "coverage_gaps": gaps,
        "active_query": next_query,
        "reasoning": [f"evaluate: sufficient={sufficient}, gaps={gaps[:3]}"],
    }


def plan_next_hop(state: AgentState) -> AgentState:
    """Advance the loop counter and record the query tried next."""
    iteration = state.get("iteration", 0) + 1
    query = state.get("active_query", "")
    return {
        "iteration": iteration,
        "hop_queries": [query],
        "reasoning": [f"hop {iteration}: retrying with {query!r}"],
    }


def generate_node(state: AgentState, deps: AgentDeps) -> AgentState:
    """Answer from the accumulated evidence, or abstain without any."""
    evidence = state.get("evidence", [])
    if not evidence:
        return {"answer": NO_EVIDENCE, "terminated_by": "no_evidence"}
    context, _ = build_context(evidence)
    answer = deps.llm(
        f"{RAG_SYSTEM_PROMPT}\n\nCONTEXT\n{context}\n\n"
        f"QUESTION\n{state['question']}\n\nANSWER"
    ).strip()
    stop = "sufficient_evidence" if state.get("evidence_sufficient") else "bounded_stop"
    return {"answer": answer, "terminated_by": stop}


def verify_node(state: AgentState, deps: AgentDeps) -> AgentState:
    """Check citations and grounding; flag low confidence for human review."""
    evidence, answer = state.get("evidence", []), state.get("answer", "")
    report = validate_citations(answer, len(evidence))
    confidence, passed = report.coverage, report.passed
    if evidence:
        context = "\n\n".join(hit["text"] for hit in evidence[:HOP_K])
        raw = deps.llm(VERIFY_PROMPT.format(context=context[:6000], answer=answer))
        words = raw.strip().upper().replace(",", " ").split()
        passed = passed and bool(words) and words[0] == "GROUNDED"
        scores = [float(w) for w in words[1:2] if w.replace(".", "", 1).isdigit()]
        confidence = min([confidence, *scores])
    return {
        "citation_coverage": report.coverage,
        "confidence": confidence,
        "needs_human": not passed or confidence < deps.confidence_floor,
        "reasoning": [f"verify: passed={passed}, confidence={confidence:.2f}"],
    }


def route_after_evaluation(state: AgentState, now: Callable[[], float] = time.time) -> str:
    """Conditional edge. Every exit is reachable and bounded."""
    if state.get("evidence_sufficient") or not state.get("active_query"):
        return "generate"
    if state.get("iteration", 0) >= state.get("max_iterations", 3):
        return "generate"  # cap reached, answer with what we have
    deadline = state.get("deadline_ts")
    if deadline is not None and now() >= deadline:
        return "generate"  # wall-clock budget spent
    return "continue"


# region book: ch15-agent-graph
def build_agent_graph(deps: AgentDeps, checkpointer: Any = None) -> Any:
    """Compile the workflow. Pass a durable checkpointer (Postgres, Redis) in production."""
    lib = require(lg_graph, "langgraph", "agents")
    graph = lib.StateGraph(AgentState)
    graph.add_node("classify", partial(classify_node, deps=deps))
    graph.add_node("rewrite", partial(rewrite_node, deps=deps))
    graph.add_node("entities", partial(entities_node, deps=deps))
    for route in ("vector", "graph", "hybrid"):
        graph.add_node(f"{route}_retrieve", partial(retrieve_node, deps=deps, route=route))
        graph.add_edge(f"{route}_retrieve", "evaluate")
    graph.add_node("evaluate", partial(evaluate_node, deps=deps))
    graph.add_node("plan_next_hop", plan_next_hop)
    graph.add_node("generate", partial(generate_node, deps=deps))
    graph.add_node("verify", partial(verify_node, deps=deps))

    graph.add_edge(lib.START, "classify")
    graph.add_edge("classify", "rewrite")
    graph.add_edge("rewrite", "entities")
    graph.add_conditional_edges(
        "entities",
        lambda state: state.get("selected_route", "hybrid"),
        {
            "vector": "vector_retrieve",
            "graph": "graph_retrieve",
            "hybrid": "hybrid_retrieve",
        },
    )
    graph.add_conditional_edges(
        "evaluate",
        route_after_evaluation,
        {"continue": "plan_next_hop", "generate": "generate"},
    )
    # The cycle re-enters at entity extraction, so a new query gets fresh anchors.
    graph.add_edge("plan_next_hop", "entities")
    graph.add_edge("generate", "verify")
    graph.add_edge("verify", lib.END)
    if checkpointer is None:
        checkpointer = require(lg_memory, "langgraph", "agents").MemorySaver()
    return graph.compile(checkpointer=checkpointer)


def run_agent(
    app: Any,
    question: str,
    filters: dict[str, Any],
    *,
    thread_id: str,
    max_iterations: int = 3,
    deadline_s: float = 15.0,
) -> AgentState:
    """Invoke the compiled graph with every bound applied."""
    initial: AgentState = {
        "question": question,
        "filters": filters,
        "iteration": 0,
        "max_iterations": max_iterations,
        "deadline_ts": time.time() + deadline_s,
    }
    config = {
        "configurable": {"thread_id": thread_id},
        # Hard ceiling on node executions, whatever the routing does.
        "recursion_limit": 6 * max_iterations + 12,
    }
    result: AgentState = app.invoke(initial, config=config)
    return result


# endregion
