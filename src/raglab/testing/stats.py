"""Significance tests and confidence intervals for evaluation (Chapter 17)."""

from __future__ import annotations

import math
import random
from typing import Any


# region book: ch17-mcnemar-s-exact-test
def mcnemar_exact(a_correct: list[bool], b_correct: list[bool]) -> dict[str, Any]:
    """Two-sided exact test on discordant pairs (only A right versus only B right)."""
    only_a = sum(a and not b for a, b in zip(a_correct, b_correct, strict=False))
    only_b = sum(b and not a for a, b in zip(a_correct, b_correct, strict=False))
    n = only_a + only_b
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p_value": 1.0}
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return {"only_a": only_a, "only_b": only_b, "p_value": min(1.0, 2 * tail)}


def paired_bootstrap(
    a: list[float], b: list[float], iterations: int = 5000, seed: int = 0
) -> dict[str, Any]:
    """Mean difference B minus A and a two-sided bootstrap p-value."""
    diffs = [y - x for x, y in zip(a, b, strict=False)]
    n = len(diffs)
    observed = sum(diffs) / n
    rng = random.Random(seed)
    centred = [d - observed for d in diffs]  # impose the null hypothesis
    extreme = 0
    for _ in range(iterations):
        sample_mean = sum(centred[rng.randrange(n)] for _ in range(n)) / n
        extreme += abs(sample_mean) >= abs(observed)
    return {"mean_diff": observed, "p_value": (extreme + 1) / (iterations + 1)}


# endregion


# region book: ch17-wilson-bootstrap-intervals-sample
def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(
    values: list[float], iterations: int = 5000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(iterations)
    )
    lo = means[int((1 - level) / 2 * iterations)]
    hi = means[min(iterations - 1, int((1 + level) / 2 * iterations))]
    return (lo, hi)


def cases_for_margin(margin: float, p: float = 0.5, z: float = 1.96) -> int:
    """Questions needed so a proportion's 95% interval half-width is at most margin."""
    return math.ceil(z * z * p * (1 - p) / (margin * margin))


# endregion
