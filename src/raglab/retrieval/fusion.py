"""Rank fusion: reciprocal rank fusion, plain and weighted."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from raglab.core.types import Hit

RRF_K = 60


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[str]:
    """Reciprocal rank fusion over lists of chunk ids, ranks starting at 1."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1.0 / (k + rank)
    return sorted(scores, key=lambda cid: scores[cid], reverse=True)


# region book: ch09-weighted-rrf
def weighted_rrf(
    result_lists: Mapping[str, Sequence[Hit]],
    weights: Mapping[str, float],
    k: int = RRF_K,
    top_k: int = 10,
) -> list[Hit]:
    """Weighted reciprocal rank fusion that keeps provenance.

    Ranks start at 1, an id contributes once per list (its best rank), and the
    fused score replaces the incomparable branch scores, so downstream code
    never mixes cosine values with BM25 values.
    """
    fused: dict[str, float] = defaultdict(float)
    best: dict[str, Hit] = {}
    for branch, hits in result_lists.items():
        weight = weights.get(branch, 1.0)
        seen: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            if hit["id"] in seen:
                continue
            seen.add(hit["id"])
            fused[hit["id"]] += weight / (k + rank)
            entry = best.setdefault(hit["id"], Hit(**{**hit, "found_by": {}}))
            entry.setdefault("found_by", {})[branch] = rank
    ranked = sorted(fused, key=lambda cid: fused[cid], reverse=True)[:top_k]
    return [Hit(**{**best[cid], "score": fused[cid]}) for cid in ranked]


# endregion
