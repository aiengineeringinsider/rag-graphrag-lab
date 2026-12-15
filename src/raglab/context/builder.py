"""Token-budgeted context construction with numbered, citable blocks."""

from __future__ import annotations

from collections.abc import Sequence

from raglab.core.protocols import TokenCounter
from raglab.core.tokens import estimate_tokens
from raglab.core.types import Hit
from raglab.rerank.selection import jaccard

HEADER_TOKENS = 20
DUPLICATE_OVERLAP = 0.75


# region book: ch12-build-context
def deduplicate(results: Sequence[Hit], overlap: float = DUPLICATE_OVERLAP) -> list[Hit]:
    """Drop near-duplicate chunks, keeping the highest-scoring instance."""
    kept: list[Hit] = []
    for candidate in results:
        if all(jaccard(candidate["text"], k["text"]) < overlap for k in kept):
            kept.append(candidate)
    return kept


def build_context(
    results: Sequence[Hit],
    *,
    token_budget: int = 2400,
    count_tokens: TokenCounter = estimate_tokens,
) -> tuple[str, list[Hit]]:
    """Assemble numbered, delimited context blocks within a token budget.

    Returns the rendered string and the hits that made it in, because the
    citation validator must check the answer against the blocks the model
    saw, not the blocks the retriever returned.
    """
    admitted: list[Hit] = []
    spent = 0
    for hit in deduplicate(results):
        cost = count_tokens(hit["text"]) + HEADER_TOKENS
        if spent + cost <= budget_left(token_budget, spent):
            admitted.append(hit)
            spent += cost
    # Strongest first, second strongest last: the middle, where attention is
    # lowest, holds the weakest evidence.
    if len(admitted) > 2:
        admitted = [admitted[0], *admitted[2:], admitted[1]]
    blocks = []
    for position, hit in enumerate(admitted, start=1):
        meta = hit.get("metadata", {})
        header = (
            f"[{position}] source={meta.get('source_uri', hit.get('doc_id', hit['id']))}"
        )
        if section := meta.get("section_path"):
            header += f" section={section}"
        blocks.append(
            f"{header} relevance={hit.get('score', 0.0):.3f}\n{hit['text'].strip()}"
        )
    return "\n\n".join(blocks), admitted


# endregion


def budget_left(token_budget: int, spent: int) -> int:
    """Total budget; a separate function so a subclass can reserve per-block slack."""
    del spent
    return token_budget
