"""A compact corrective RAG graph with checkpointed threads (Chapter 15)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypedDict

from raglab.core.optional import optional_import, require

lg_graph = optional_import("langgraph.graph")
lg_memory = optional_import("langgraph.checkpoint.memory")


# region book: ch15-compact-corrective-rag-graph
class RAGState(TypedDict, total=False):
    question: str
    query: str
    documents: list[dict[str, Any]]
    attempts: int
    answer: str
    stop: str


def build_rag_graph(
    retrieve: Callable[[str], list[dict[str, Any]]],
    is_relevant: Callable[[str, dict[str, Any]], bool],
    generate: Callable[[str, list[dict[str, Any]]], str],
    rewrite: Callable[[str, int], str],
    *,
    max_attempts: int = 2,
    checkpointer: Any = None,
) -> Any:
    """Compile the graph. Pass a durable checkpointer (Postgres, Redis) in production."""
    graph_lib = require(lg_graph, "langgraph", "agents")
    end, start, state_graph = graph_lib.END, graph_lib.START, graph_lib.StateGraph

    def retrieve_node(state: RAGState) -> RAGState:
        query = state.get("query") or state["question"]
        docs = [d for d in retrieve(query) if is_relevant(state["question"], d)]
        return {"query": query, "documents": docs, "attempts": state.get("attempts", 0) + 1}

    def route(state: RAGState) -> str:
        if state["documents"]:
            return "generate"
        return "rewrite" if state["attempts"] < max_attempts else "give_up"

    def rewrite_node(state: RAGState) -> RAGState:
        return {"query": rewrite(state["question"], state["attempts"])}

    def generate_node(state: RAGState) -> RAGState:
        return {
            "answer": generate(state["question"], state["documents"]),
            "stop": "answered",
        }

    def give_up_node(state: RAGState) -> RAGState:
        return {"answer": "INSUFFICIENT_EVIDENCE", "stop": "no_relevant_documents"}

    g = state_graph(RAGState)
    g.add_node("retrieve", retrieve_node)
    g.add_node("rewrite", rewrite_node)
    g.add_node("generate", generate_node)
    g.add_node("give_up", give_up_node)
    g.add_edge(start, "retrieve")
    g.add_conditional_edges("retrieve", route, ["generate", "rewrite", "give_up"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", end)
    g.add_edge("give_up", end)
    if checkpointer is None:  # in-process only: fine for tests and single replicas
        checkpointer = require(lg_memory, "langgraph", "agents").InMemorySaver()
    return g.compile(checkpointer=checkpointer)


# endregion
