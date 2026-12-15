"""Inter-annotator agreement (Chapter 16)."""

from __future__ import annotations

from collections import Counter


# region book: ch16-cohen-s-kappa-two
def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Agreement beyond chance between two raters labelling the same items."""
    if len(a) != len(b) or not a:
        raise ValueError("ratings must be non-empty and aligned")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=False)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


# endregion
