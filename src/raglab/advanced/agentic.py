"""Agentic retrieval: bounded tool loops, iterative retrieval, plans, Self-RAG."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from raglab.core.protocols import PromptFn
from raglab.core.types import Hit

Tool = Callable[[str], list[Hit]]
EVIDENCE_PREVIEW_CHARS = 200

TOOL_PROMPT = """Tools:
{menu}
Question: {question}
Evidence so far:
{seen}
Reply with JSON {{"tool": name, "input": text}} or {{"tool": "finish"}}."""

NEXT_QUERY_PROMPT = """Question: {question}
Evidence:
{notes}
If the evidence answers the question, reply DONE. Otherwise reply with the single
search query that finds the missing fact."""


@dataclass(frozen=True, slots=True)
class Step:
    tool: str
    input: str
    results: int


@dataclass
class AgentTrace:
    evidence: list[Hit] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    stop_reason: str = "max_steps"


# region book: ch11-tool-loop
def agentic_retrieve(
    question: str,
    llm: PromptFn,
    tools: Mapping[str, Tool],
    descriptions: Mapping[str, str],
    max_steps: int = 4,
) -> AgentTrace:
    """Let the model pick tools until it finishes, hits the cap, or repeats itself."""
    trace = AgentTrace()
    menu = "\n".join(f"- {name}: {descriptions.get(name, '')}" for name in tools)
    for _ in range(max_steps):
        seen = "\n".join(
            f"[{i}] {e['text'][:EVIDENCE_PREVIEW_CHARS]}"
            for i, e in enumerate(trace.evidence)
        )
        try:
            action = json.loads(
                llm(TOOL_PROMPT.format(menu=menu, question=question, seen=seen))
            )
        except json.JSONDecodeError:
            trace.stop_reason = "unparseable"
            break
        name, arg = action.get("tool"), str(action.get("input", question))
        if name == "finish" or name not in tools:
            trace.stop_reason = "finish" if name == "finish" else f"unknown tool {name}"
            break
        if any(s.tool == name and s.input == arg for s in trace.steps):
            trace.stop_reason = "repeated call"
            break
        results = tools[name](arg)
        trace.steps.append(Step(name, arg, len(results)))
        trace.evidence += results
    return trace


# endregion


# region book: ch11-iterative
def iterative_retrieve(
    question: str, llm: PromptFn, retrieve: Tool, max_rounds: int = 3
) -> tuple[list[Hit], list[str]]:
    """Retrieve, read, ask for the next query or DONE, and repeat."""
    evidence: list[Hit] = []
    seen: set[str] = set()
    queries = [question]
    for _ in range(max_rounds):
        for hit in retrieve(queries[-1]):
            if hit["id"] not in seen:
                seen.add(hit["id"])
                evidence.append(hit)
        notes = "\n".join(e["text"] for e in evidence)
        nxt = llm(NEXT_QUERY_PROMPT.format(question=question, notes=notes)).strip()
        if not nxt or nxt.upper().startswith("DONE") or nxt in queries:
            break
        queries.append(nxt)
    return evidence, queries


# endregion


@dataclass(frozen=True, slots=True)
class RetrievalPlan:
    name: str
    retrieve: bool
    k: int = 5
    iterative: bool = False
    max_rounds: int = 1


PLANS: dict[str, RetrievalPlan] = {
    "no_retrieval": RetrievalPlan("no_retrieval", retrieve=False, k=0),
    "single": RetrievalPlan("single", retrieve=True, k=5),
    "multi_hop": RetrievalPlan(
        "multi_hop", retrieve=True, k=8, iterative=True, max_rounds=3
    ),
}


# region book: ch11-plans
def adaptive_plan(question: str, classify: Callable[[str], str]) -> RetrievalPlan:
    """Map the classifier's label to a plan; unknown labels get single retrieval."""
    return PLANS.get(classify(question), PLANS["single"])


# endregion


def _yes(text: str) -> bool:
    return text.strip().lower().startswith("yes")


@dataclass(frozen=True, slots=True)
class SelfRagResult:
    answer: str
    retrieved: bool
    supported: bool | None


# region book: ch11-self-rag
def self_rag_answer(
    question: str, llm: PromptFn, retrieve: Tool, max_attempts: int = 2
) -> SelfRagResult:
    """Decide to retrieve, filter by relevance, generate, check support, or abstain."""
    if not _yes(llm(f"Does answering this need document lookup? yes or no.\n{question}")):
        return SelfRagResult(llm(question), retrieved=False, supported=None)
    docs = [
        d
        for d in retrieve(question)
        if _yes(
            llm(
                "Is this passage relevant to the question? yes or no.\n"
                f"Question: {question}\nPassage: {d['text']}"
            )
        )
    ]
    if not docs:
        return SelfRagResult("I could not find relevant sources.", True, False)
    context = "\n\n".join(d["text"] for d in docs)
    for _ in range(max_attempts):
        answer = llm(
            f"Answer using only the context.\nContext:\n{context}\nQuestion: {question}"
        )
        if _yes(
            llm(
                "Is every claim in the answer supported by the context? yes or no.\n"
                f"Context:\n{context}\nAnswer: {answer}"
            )
        ):
            return SelfRagResult(answer, retrieved=True, supported=True)
    return SelfRagResult(
        "I could not produce an answer supported by the sources.",
        retrieved=True,
        supported=False,
    )


# endregion
