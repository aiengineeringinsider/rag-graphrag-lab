"""Final context selection: MMR, group diversity, dedup, compression, thresholds."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from datetime import date

import numpy as np
from numpy.typing import NDArray

from raglab.chunking.sentences import split_sentences
from raglab.core.types import Hit

SentenceScorer = Callable[[str, str], float]


# region book: ch10-mmr
def mmr(
    query_vec: NDArray[np.float32],
    doc_vecs: NDArray[np.float32],
    k: int = 5,
    lam: float = 0.7,
) -> list[int]:
    """Return indices of k documents balancing relevance and novelty.

    Vectors must be L2-normalized so dot products are cosine similarities.
    """
    relevance = doc_vecs @ query_vec
    selected: list[int] = []
    remaining = list(range(len(doc_vecs)))
    while remaining and len(selected) < k:
        if selected:
            redundancy = doc_vecs[remaining] @ doc_vecs[selected].T  # (R, S)
            scores = lam * relevance[remaining] - (1 - lam) * redundancy.max(axis=1)
            best = remaining[int(np.argmax(scores))]
        else:
            best = max(remaining, key=lambda i: float(relevance[i]))
        selected.append(best)
        remaining.remove(best)
    return selected


# endregion


# region book: ch10-diverse
def diverse_select(
    candidates: Sequence[Hit], k: int, group_key: str = "doc_id"
) -> list[Hit]:
    """Pick the best item from each group in turn. Candidates arrive best first."""
    groups: dict[str, deque[Hit]] = defaultdict(deque)
    for c in candidates:
        groups[str(c.get(group_key, c["id"]))].append(c)
    queues = list(groups.values())
    selected: list[Hit] = []
    while len(selected) < k and any(queues):
        for queue in queues:
            if queue and len(selected) < k:
                selected.append(queue.popleft())
    return selected


# endregion


# region book: ch10-redundant
def jaccard(a: str, b: str) -> float:
    sa, sb = set(a.lower().split()), set(b.lower().split())
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def remove_redundant(candidates: Sequence[Hit], threshold: float = 0.8) -> list[Hit]:
    """Keep a candidate only if it is not too similar to any kept candidate."""
    kept: list[Hit] = []
    for c in candidates:
        if all(jaccard(c["text"], k["text"]) < threshold for k in kept):
            kept.append(c)
    return kept


# endregion


# region book: ch10-compress
def compress_chunk(
    query: str,
    text: str,
    score: SentenceScorer,
    *,
    keep_ratio: float = 0.5,
    min_sentences: int = 1,
    neighbours: bool = True,
) -> str:
    """Keep the most query-relevant sentences in their original order."""
    sentences = split_sentences(text)
    if len(sentences) <= min_sentences:
        return text
    ranked = sorted(
        range(len(sentences)), key=lambda i: score(query, sentences[i]), reverse=True
    )
    keep = set(ranked[: max(min_sentences, int(len(sentences) * keep_ratio))])
    if neighbours:  # keep local context around the hits
        keep |= {i + d for i in keep for d in (-1, 1) if 0 <= i + d < len(sentences)}
    return " ".join(sentences[i] for i in sorted(keep))


# endregion


# region book: ch10-freshness
def final_relevance(
    rerank_logit: float,
    updated: date,
    today: date,
    *,
    freshness_weight: float = 0.1,
    half_life_days: int = 180,
) -> float:
    """Sigmoid of the reranker logit plus a small, decaying freshness bonus."""
    relevance = 1.0 / (1.0 + math.exp(-rerank_logit))
    age = max((today - updated).days, 0)
    freshness: float = 0.5 ** (age / half_life_days)
    return (1 - freshness_weight) * relevance + freshness_weight * freshness


# endregion


# region book: ch10-top-n
def select_top_n(
    reranked: Sequence[Hit], n: int, min_score: float, max_gap: float | None = None
) -> list[Hit]:
    """Up to n candidates above min_score and within max_gap of the best.

    An empty result means: abstain or fall back. It is not an error.
    """
    if not reranked:
        return []
    best = reranked[0].get("score", 0.0)
    chosen = []
    for c in reranked[:n]:
        score = c.get("score", 0.0)
        if score < min_score or (max_gap is not None and best - score > max_gap):
            break
        chosen.append(c)
    return chosen


# endregion
