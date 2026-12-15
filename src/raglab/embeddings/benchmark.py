"""Compare embedding models on your own golden set."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from raglab.core.protocols import Embedder
from raglab.embeddings.similarity import l2_normalize


@dataclass(frozen=True, slots=True)
class GoldenQuery:
    query: str
    relevant: frozenset[str]


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    model: str
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    index_seconds: float


def recall_at_k(
    retrieved: Sequence[str], relevant: set[str] | frozenset[str], k: int
) -> float:
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str] | frozenset[str]) -> float:
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved: Sequence[str], relevant: set[str] | frozenset[str], k: int
) -> float:
    dcg = sum(1 / math.log2(r + 1) for r, d in enumerate(retrieved[:k], 1) if d in relevant)
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


# region book: ch05-benchmark
def benchmark_model(
    embedder: Embedder,
    chunks: Mapping[str, str],
    golden: Sequence[GoldenQuery],
    k: int = 10,
) -> BenchmarkResult:
    """Index the chunks once, then score every golden query exhaustively."""
    ids = list(chunks)
    start = time.perf_counter()
    matrix = l2_normalize(embedder.embed_documents([chunks[i] for i in ids]))
    index_seconds = time.perf_counter() - start
    recall, mrr, ndcg = [], [], []
    for item in golden:
        q = l2_normalize(embedder.embed_query(item.query))
        ranked = [ids[i] for i in np.argsort(-(matrix @ q))[:k]]
        recall.append(recall_at_k(ranked, item.relevant, k))
        mrr.append(reciprocal_rank(ranked, item.relevant))
        ndcg.append(ndcg_at_k(ranked, item.relevant, k))
    return BenchmarkResult(
        embedder.name,
        float(np.mean(recall)),
        float(np.mean(mrr)),
        float(np.mean(ndcg)),
        index_seconds,
    )


# endregion
