"""Bounded iterative multi-hop retrieval and ambiguity detection."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from raglab.core.protocols import PromptFn
from raglab.core.types import Hit

NEXT_HOP_PROMPT = """Question: {question}
Evidence so far:
{evidence}
If the evidence answers the question, reply DONE. Otherwise reply with the single next
search query needed to find the missing fact. Reply with DONE or the query only."""


# region book: ch08-multi-hop
def multi_hop_retrieve(
    question: str, llm: PromptFn, retrieve: Callable[[str], list[str]], max_hops: int = 3
) -> list[str]:
    """Retrieve, ask the model for the missing fact, repeat within a hop budget."""
    evidence: list[str] = []
    query, seen = question, set()
    for _ in range(max_hops):
        if query.lower() in seen:  # novelty guard against loops
            break
        seen.add(query.lower())
        evidence += [c for c in retrieve(query) if c not in evidence]
        step = llm(
            NEXT_HOP_PROMPT.format(question=question, evidence="\n".join(evidence))
        ).strip()
        if step.upper().startswith("DONE"):
            break
        query = step
    return evidence


# endregion


# region book: ch08-ambiguity
def detect_ambiguity(
    results: Sequence[Hit], key: str = "entity", margin: float = 0.05
) -> list[str]:
    """Competing interpretations when top results tie across different entities."""
    if not results:
        return []
    best = results[0].get("score", 0.0)
    contenders: list[str] = []
    for hit in results:
        if best - hit.get("score", 0.0) > margin:
            break
        entity = hit.get("metadata", {}).get(key)
        if entity and entity not in contenders:
            contenders.append(entity)
    return contenders if len(contenders) > 1 else []


# endregion
