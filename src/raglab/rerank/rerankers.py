"""Reranking behind one interface: any ``CrossScorer`` reorders candidates."""

from __future__ import annotations

import hashlib
from collections.abc import MutableMapping, Sequence
from typing import Any

from raglab.core.optional import optional_import, require
from raglab.core.protocols import CrossScorer
from raglab.core.types import Hit

flag_embedding = optional_import("FlagEmbedding")


# region book: ch10-rerank
def rerank(
    query: str,
    candidates: Sequence[Hit],
    scorer: CrossScorer,
    top_n: int = 5,
    batch_size: int = 32,
) -> list[Hit]:
    """Rescore candidates with any pairwise scorer and return the top_n, best first.

    The first-stage score is kept as ``first_stage_score``; ``score`` becomes the
    reranker's, so later thresholds compare like with like.
    """
    scores: list[float] = []
    for start in range(0, len(candidates), batch_size):
        batch = candidates[start : start + batch_size]
        scores += scorer.score(query, [c["text"] for c in batch])
    ranked = sorted(
        zip(candidates, scores, strict=True), key=lambda cs: cs[1], reverse=True
    )
    return [
        Hit(
            **{
                **c,
                "score": float(s),
                "metadata": {
                    **c.get("metadata", {}),
                    "first_stage_score": c.get("score", 0.0),
                },
            }
        )
        for c, s in ranked[:top_n]
    ]


# endregion


# region book: ch10-scorers
class BGEScorer:
    """BAAI BGE reranker v2 via FlagEmbedding; scores normalised to [0, 1]."""

    def __init__(
        self, model_name: str = "BAAI/bge-reranker-v2-m3", *, use_fp16: bool = True
    ) -> None:
        lib = require(flag_embedding, "FlagEmbedding", "local")
        self._model = lib.FlagReranker(model_name, use_fp16=use_fp16)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        raw = self._model.compute_score([[query, p] for p in passages], normalize=True)
        return [float(s) for s in raw]


class CohereScorer:
    """Cohere Rerank through its HTTP client object (``cohere.ClientV2``)."""

    def __init__(self, client: Any, model: str = "rerank-v3.5") -> None:
        self._client, self._model = client, model

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        response = self._client.rerank(
            model=self._model, query=query, documents=list(passages), top_n=len(passages)
        )
        scores = [0.0] * len(passages)
        for result in response.results:
            scores[result.index] = float(result.relevance_score)
        return scores


# endregion


# region book: ch10-cache-skip
class CachedScorer:
    """Wrap a scorer with a cache keyed by (query hash, passage hash)."""

    def __init__(
        self,
        scorer: CrossScorer,
        store: MutableMapping[tuple[str, str], float] | None = None,
    ) -> None:
        self.scorer = scorer
        self.store: MutableMapping[tuple[str, str], float] = {} if store is None else store

    @staticmethod
    def _h(text: str) -> str:
        return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        qh = self._h(query)
        keys = [(qh, self._h(p)) for p in passages]
        missing = [i for i, key in enumerate(keys) if key not in self.store]
        if missing:
            fresh = self.scorer.score(query, [passages[i] for i in missing])
            for i, s in zip(missing, fresh, strict=True):
                self.store[keys[i]] = s
        return [self.store[key] for key in keys]


def should_rerank(first_stage: Sequence[Hit], route: str, dominance: float = 0.25) -> bool:
    """Skip reranking for identifier routes or when the top hit clearly dominates."""
    if route == "identifier" or len(first_stage) < 2:
        return False
    return first_stage[0].get("score", 0.0) - first_stage[1].get("score", 0.0) < dominance


# endregion
