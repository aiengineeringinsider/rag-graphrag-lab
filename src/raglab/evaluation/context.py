"""Context precision, recall, and utilisation (Chapter 16)."""

from __future__ import annotations

from collections.abc import Callable


# region book: ch16-context-precision-context-recall
def context_precision(useful: list[bool]) -> float | None:
    """useful[i] says whether the chunk at rank i+1 helped; rank-weighted precision."""
    if not any(useful):
        return 0.0 if useful else None
    hits, total = 0, 0.0
    for i, u in enumerate(useful, start=1):
        if u:
            hits += 1
            total += hits / i
    return total / hits


def context_recall(
    reference_claims: list[str], context: str, supported: Callable[[str, str], bool]
) -> float | None:
    """Fraction of reference claims supported by the retrieved context."""
    if not reference_claims:
        return None
    return sum(supported(c, context) for c in reference_claims) / len(reference_claims)


# endregion


# region book: ch16-chunk-level-relevant-only
def context_utilization(
    retrieved: list[str], used: set[str], relevant: set[str] | None = None
) -> dict[str, float | None]:
    """used = chunk ids that supported at least one answer claim."""
    out: dict[str, float | None] = {
        "utilization": len(used & set(retrieved)) / len(retrieved) if retrieved else 0.0
    }
    if relevant is not None:
        rel = relevant & set(retrieved)
        out["relevant_utilization"] = len(used & rel) / len(rel) if rel else None
    return out


# endregion
