"""A rule-first query classifier with an LLM fallback, and a route table."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal, get_args

from raglab.core.protocols import PromptFn

QueryClass = Literal[
    "identifier",
    "factual",
    "comparison",
    "multi_hop",
    "summary",
    "follow_up",
    "out_of_scope",
]
CLASSES: tuple[str, ...] = get_args(QueryClass)
DEFAULT_CLASS: QueryClass = "factual"

IDENTIFIER = re.compile(r"\b[A-Z]{2,}[-_]?\d{2,}\b")
COMPARISON = re.compile(r"\b(compare|versus|vs\.?|difference between)\b")
FOLLOW_UP_START = re.compile(r"^(and|what about|how about|also)\b")
FOLLOW_UP_END = re.compile(r"\b(it|that|they)\b\??$")

CLASSIFY_PROMPT = """Classify the user question into exactly one class:
{classes}
Return JSON: {{"label": "<class>", "confidence": <0..1>}}
Question: {question}"""


# region book: ch08-classify
def classify_by_rules(question: str) -> tuple[QueryClass, float] | None:
    """Patterns that are cheap, precise, and need no model call."""
    q = question.lower()
    if IDENTIFIER.search(question):
        return "identifier", 1.0
    if COMPARISON.search(q):
        return "comparison", 0.9
    if FOLLOW_UP_START.match(q) or FOLLOW_UP_END.search(q):
        return "follow_up", 0.8
    return None


def classify_query(
    question: str, llm: PromptFn | None = None, min_confidence: float = 0.6
) -> tuple[QueryClass, float]:
    """Cheap rules first; the model only sees what the rules cannot decide."""
    if (by_rule := classify_by_rules(question)) is not None:
        return by_rule
    if llm is None:
        return DEFAULT_CLASS, 0.5
    try:
        reply = json.loads(
            llm(CLASSIFY_PROMPT.format(classes=", ".join(CLASSES), question=question))
        )
        label, confidence = reply.get("label"), float(reply.get("confidence", 0))
    except (ValueError, TypeError, AttributeError):
        return DEFAULT_CLASS, 0.0
    if label not in CLASSES or confidence < min_confidence:
        return DEFAULT_CLASS, confidence  # safe default path
    return label, confidence


# endregion


# region book: ch08-routes
@dataclass(frozen=True, slots=True)
class Route:
    name: str
    retrievers: tuple[str, ...]
    transforms: tuple[str, ...] = ()
    rerank: bool = True
    top_k: int = 5


ROUTES: dict[str, Route] = {
    "identifier": Route("identifier", ("bm25",), rerank=False, top_k=3),
    "factual": Route("factual", ("dense", "bm25")),
    "comparison": Route("comparison", ("dense", "bm25"), ("decompose",), top_k=8),
    "multi_hop": Route("multi_hop", ("dense", "graph"), ("decompose", "iterate"), top_k=8),
    "summary": Route("summary", ("dense",), ("step_back",), top_k=12),
    "follow_up": Route("follow_up", ("dense", "bm25"), ("condense",)),
    "out_of_scope": Route("out_of_scope", (), rerank=False, top_k=0),
}


def route_query(label: str) -> Route:
    return ROUTES.get(label, ROUTES[DEFAULT_CLASS])


# endregion
