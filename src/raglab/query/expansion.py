"""LLM query expansion: multi-query, sub-questions, HyDE, and step-back."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from raglab.core.protocols import PromptFn
from raglab.retrieval.fusion import rrf_fuse

IdRetriever = Callable[[str], list[str]]
LIST_MARKERS = " -*0123456789."

MULTI_QUERY_PROMPT = """Write {n} different search queries that ask the same thing as the
question below, using different wording. One per line, no numbering.
Question: {question}"""

SUBQ_PROMPT = """Break the question into at most {n} sub-questions that can each be answered
from a single document search. For each, name the source from {sources}.
Return JSON: [{{"question": "...", "source": "..."}}]
Question: {question}"""

HYDE_PROMPT = """Write a short passage (3 to 4 sentences) from a company document that
would answer the question. Use a formal, factual style.
Question: {question}"""

STEP_BACK_PROMPT = """Given a specific question, write one more general question about the
underlying policy, concept, or principle needed to answer it. Return only the question.
Specific question: {question}"""


@dataclass(frozen=True, slots=True)
class SubQuestion:
    question: str
    source: str


# region book: ch08-multi-query
def generate_variants(question: str, llm: PromptFn, n: int = 3) -> list[str]:
    """The original question plus up to n distinct paraphrases."""
    reply = llm(MULTI_QUERY_PROMPT.format(n=n, question=question))
    lines = [line.strip(LIST_MARKERS) for line in reply.splitlines()]
    variants = [v for v in lines if v and v.lower() != question.lower()][:n]
    return [question, *variants]  # always keep the original


def multi_query_retrieve(
    question: str, llm: PromptFn, retrieve: IdRetriever, n: int = 3, top_k: int = 10
) -> list[str]:
    return rrf_fuse([retrieve(v) for v in generate_variants(question, llm, n)])[:top_k]


# endregion


# region book: ch08-sub-questions
def generate_sub_questions(
    question: str, llm: PromptFn, sources: Sequence[str], n: int = 4
) -> list[SubQuestion]:
    """Validated sub-questions; any parse failure degrades to the original question."""
    fallback = [SubQuestion(question, sources[0])]
    try:
        items = json.loads(
            llm(SUBQ_PROMPT.format(n=n, sources=list(sources), question=question))
        )
    except ValueError:
        return fallback
    if not isinstance(items, list):
        return fallback
    subs = [
        SubQuestion(
            str(i["question"]),
            str(i["source"]) if i.get("source") in sources else sources[0],
        )
        for i in items
        if isinstance(i, dict) and i.get("question")
    ]
    return subs[:n] or fallback


# endregion


# region book: ch08-hyde
def hyde_query_text(question: str, llm: PromptFn) -> str:
    """Text to embed for retrieval: the question plus a hypothetical answer passage."""
    passage = llm(HYDE_PROMPT.format(question=question)).strip()
    return f"{question}\n\n{passage}" if passage else question


# endregion


# region book: ch08-step-back
def step_back_queries(question: str, llm: PromptFn) -> list[str]:
    """The general question first, then the specific one."""
    general = llm(STEP_BACK_PROMPT.format(question=question)).strip()
    return [general, question] if general and general != question else [question]


# endregion
