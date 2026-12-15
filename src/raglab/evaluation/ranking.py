"""Ranking metrics: precision, recall, MRR, MAP, NDCG (Chapter 16)."""

from __future__ import annotations

import math


# region book: ch16-precision-recall-hit-rate
def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(1 for r in retrieved[:k] if r in relevant) / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float | None:
    """None when nothing is relevant (unanswerable), so the question is not averaged."""
    if not relevant:
        return None
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def hit_rate_at_k(retrieved: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    return 1.0 if any(r in relevant for r in retrieved[:k]) else 0.0


def mean_defined(values: list[float | None]) -> float:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


# endregion


# region book: ch16-reciprocal-rank-average-precision
def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(retrieved, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def average_precision(retrieved: list[str], relevant: set[str]) -> float | None:
    if not relevant:
        return None
    hits, total = 0, 0.0
    for i, r in enumerate(retrieved, start=1):
        if r in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant)


def ndcg_at_k(retrieved: list[str], grades: dict[str, int], k: int) -> float | None:
    """grades maps item id to graded relevance (0 = not relevant)."""
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
    if not ideal:
        return None
    dcg = sum(
        (2 ** grades.get(r, 0) - 1) / math.log2(i + 1)
        for i, r in enumerate(retrieved[:k], start=1)
    )
    idcg = sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return float(dcg / idcg)


# endregion
