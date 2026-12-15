"""Corrective RAG: grade retrieved evidence and act before the generator runs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

from raglab.core.protocols import CrossScorer, Filters, PromptFn, Retriever
from raglab.core.types import Hit
from raglab.query.expansion import hyde_query_text
from raglab.rerank.rerankers import rerank


class CragAction(StrEnum):
    CORRECT = "correct"
    AMBIGUOUS = "ambiguous"
    INCORRECT = "incorrect"


@dataclass(frozen=True, slots=True)
class CragResult:
    action: CragAction
    evidence: list[Hit]


# region book: ch11-crag
def corrective_retrieve(
    question: str,
    retrieve: Callable[[str], list[Hit]],
    grade: Callable[[str, str], float],
    fallback_search: Callable[[str], list[Hit]],
    *,
    rewrite: Callable[[str], str] = str,
    upper: float = 0.7,
    lower: float = 0.3,
) -> CragResult:
    """Grade retrieval and pick correct, ambiguous, or incorrect, as in CRAG."""
    scored = [(d, grade(question, d["text"])) for d in retrieve(question)]
    best = max((s for _, s in scored), default=0.0)
    kept = [d for d, s in scored if s >= lower]
    if best >= upper:
        return CragResult(CragAction.CORRECT, kept)
    extra = fallback_search(rewrite(question))
    if best < lower:
        return CragResult(CragAction.INCORRECT, extra)
    return CragResult(CragAction.AMBIGUOUS, kept + extra)


# endregion


class QueryKind(StrEnum):
    FACTUAL = "factual"  # single fact lookup
    CONCEPTUAL = "conceptual"  # explanation, definition
    COMPARATIVE = "comparative"  # two or more entities compared
    RELATIONAL = "relational"  # needs entity relationships
    AGGREGATE = "aggregate"  # counting, ranking, summarizing


@dataclass(frozen=True, slots=True)
class Policy:
    transform: str | None
    k: int
    rerank: bool


CLASSIFY_PROMPT = """Classify the question into exactly one category.

factual      - asks for a single specific fact
conceptual   - asks for an explanation or definition
comparative  - compares two or more things
relational   - asks how entities are connected
aggregate    - asks to count, rank, or summarize across many items

Output the category name only.

QUESTION: {question}
CATEGORY:"""


def classify_kind(question: str, llm: PromptFn) -> QueryKind:
    """One-word query classification; unknown replies fall back to CONCEPTUAL."""
    raw = llm(CLASSIFY_PROMPT.format(question=question)).strip().lower()
    return next(
        (kind for kind in QueryKind if kind.value in raw), QueryKind.CONCEPTUAL
    )  # safe default, never crash on routing


@dataclass
class AdaptiveOutcome:
    results: list[Hit]
    kind: QueryKind
    attempts: int
    corrections: list[str] = field(default_factory=list)


# region book: ch11-adaptive
# Each policy is a budget decision, expressed declaratively.
ROUTING_POLICY: dict[QueryKind, Policy] = {
    QueryKind.FACTUAL: Policy(transform=None, k=5, rerank=False),
    QueryKind.CONCEPTUAL: Policy(transform="hyde", k=12, rerank=True),
    QueryKind.COMPARATIVE: Policy(transform="multi_query", k=20, rerank=True),
    QueryKind.RELATIONAL: Policy(transform="entities", k=15, rerank=True),
    QueryKind.AGGREGATE: Policy(transform="multi_query", k=30, rerank=True),
}


class AdaptiveRetriever:
    """Route by query kind, then correct when the graded context is weak."""

    def __init__(
        self,
        base: Retriever,
        scorer: CrossScorer,
        llm: PromptFn,
        *,
        relevance_floor: float = 0.5,
        max_attempts: int = 2,
    ) -> None:
        self.base, self.scorer, self.llm = base, scorer, llm
        self.relevance_floor = relevance_floor
        self.max_attempts = max_attempts

    def classify(self, question: str) -> QueryKind:
        return classify_kind(question, self.llm)

    def retrieve_adaptive(
        self, question: str, filters: Filters | None = None
    ) -> AdaptiveOutcome:
        kind = self.classify(question)
        policy, outcome = ROUTING_POLICY[kind], AdaptiveOutcome([], kind, 0)
        for attempt in range(1, self.max_attempts + 1):
            outcome.attempts = attempt
            query = (
                hyde_query_text(question, self.llm)
                if policy.transform == "hyde"
                else question
            )
            results = self.base.retrieve(query, policy.k, filters)
            if policy.rerank and results:
                results = rerank(question, results, self.scorer, top_n=policy.k)
            # Corrective grading, applied before the generator ever runs.
            strong = [r for r in results if r.get("score", 0.0) >= self.relevance_floor]
            if strong or attempt == self.max_attempts:
                outcome.results = strong or results
                return outcome
            outcome.corrections.append(f"attempt {attempt}: weak context, widening")
            policy = Policy(transform="multi_query", k=policy.k * 2, rerank=True)
        return outcome

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[Hit]:
        return self.retrieve_adaptive(query, filters).results[:k]


# endregion
