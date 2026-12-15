"""Hybrid retrieval: concurrent branches, score normalisation, fusion, diversity."""

from __future__ import annotations

import asyncio
import statistics
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor

from raglab.core.protocols import Filters, Retriever
from raglab.core.types import Hit
from raglab.retrieval.fusion import RRF_K, weighted_rrf

AsyncBranch = Callable[[str, Filters, int], Awaitable[list[Hit]]]
Normalizer = Callable[[Mapping[str, float]], dict[str, float]]


# region book: ch09-threshold
def calibrate_threshold(
    answerable: Sequence[float],
    unanswerable: Sequence[float],
    false_answer_cost: float = 3.0,
) -> float:
    """Pick the top-score threshold minimizing weighted errors on labelled questions.

    answerable: best retrieval score for questions the corpus can answer.
    unanswerable: best retrieval score for questions it cannot.
    """
    candidates = sorted(set(answerable) | set(unanswerable))

    def cost(t: float) -> float:
        false_refusals = sum(s < t for s in answerable)
        false_answers = sum(s >= t for s in unanswerable)
        return false_refusals + false_answer_cost * false_answers

    return min(candidates, key=cost) if candidates else 0.0


def apply_threshold(results: Sequence[Hit], threshold: float) -> list[Hit]:
    return [r for r in results if r.get("score", 0.0) >= threshold]


# endregion


# region book: ch09-concurrent
async def hybrid_candidates(
    query: str,
    filters: Filters,
    dense: AsyncBranch,
    sparse: AsyncBranch,
    *,
    k: int = 50,
    timeout_s: float = 0.06,
) -> dict[str, list[Hit]]:
    """Run both branches concurrently. A branch that times out contributes nothing."""

    async def guarded(name: str, branch: Awaitable[list[Hit]]) -> tuple[str, list[Hit]]:
        try:
            return name, await asyncio.wait_for(branch, timeout=timeout_s)
        except TimeoutError:
            return name, []  # degrade, do not fail the request

    pairs = await asyncio.gather(
        guarded("dense", dense(query, filters, k)),
        guarded("bm25", sparse(query, filters, k)),
    )
    return dict(pairs)


# endregion


# region book: ch09-normalize
def min_max_normalize(scores: Mapping[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi == lo:
        return dict.fromkeys(scores, 1.0)
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def z_score_normalize(scores: Mapping[str, float]) -> dict[str, float]:
    if len(scores) < 2:
        return dict.fromkeys(scores, 0.0)
    mu, sigma = statistics.mean(scores.values()), statistics.pstdev(scores.values())
    return {k: 0.0 if sigma == 0 else (v - mu) / sigma for k, v in scores.items()}


# endregion


# region book: ch09-weighted-fusion
def weighted_fusion(
    dense: Mapping[str, float],
    sparse: Mapping[str, float],
    alpha: float = 0.5,
    normalize: Normalizer = min_max_normalize,
) -> list[tuple[str, float]]:
    """Combine {chunk_id: score} maps. A missing score counts as zero after scaling."""
    d, s = normalize(dense), normalize(sparse)
    fused = {i: alpha * d.get(i, 0.0) + (1 - alpha) * s.get(i, 0.0) for i in d.keys() | s}
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


# endregion


# region book: ch09-merge
def merge_results(branches: Mapping[str, Sequence[Hit]], order: Sequence[str]) -> list[Hit]:
    """Attach {branch: rank} provenance to each hit, in the fused order."""
    merged: dict[str, Hit] = {}
    for branch, results in branches.items():
        for rank, item in enumerate(results, start=1):
            entry = merged.setdefault(item["id"], Hit(**{**item, "found_by": {}}))
            entry.setdefault("found_by", {})[branch] = rank
    return [merged[i] for i in order if i in merged]


# endregion


# region book: ch09-cap
def cap_per_document(results: Sequence[Hit], max_per_doc: int = 3) -> list[Hit]:
    """Keep at most max_per_doc chunks from any single document, preserving order."""
    counts: Counter[str] = Counter()
    kept = []
    for item in results:
        doc = item.get("doc_id", item["id"])
        if counts[doc] < max_per_doc:
            kept.append(item)
            counts[doc] += 1
    return kept


# endregion


# region book: ch09-hybrid-retriever
class HybridRetriever:
    """Dense and lexical retrieval fused by weighted RRF, run concurrently."""

    def __init__(
        self,
        dense: Retriever,
        lexical: Retriever,
        *,
        dense_weight: float = 0.6,
        k: int = RRF_K,
        candidate_multiplier: int = 4,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self.dense, self.lexical = dense, lexical
        self.weights = {"dense": dense_weight, "bm25": 1.0 - dense_weight}
        self.k = k
        self.candidate_multiplier = candidate_multiplier  # over-retrieve per branch
        self._pool = executor or ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="hybrid"
        )

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[Hit]:
        n = k * self.candidate_multiplier
        dense = self._pool.submit(self.dense.retrieve, query, n, filters)
        lexical = self._pool.submit(self.lexical.retrieve, query, n, filters)
        branches = {"dense": dense.result(), "bm25": lexical.result()}
        return weighted_rrf(branches, self.weights, k=self.k, top_k=k)


# endregion
