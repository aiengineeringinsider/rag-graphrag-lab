"""Measure approximate nearest-neighbour recall against exact search."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from raglab.core.optional import optional_import, require

faiss = optional_import("faiss")
EF_CONSTRUCTION = 200


# region book: ch06-ann-eval
def exact_top_k(
    queries: NDArray[np.float32], vectors: NDArray[np.float32], k: int
) -> NDArray[np.int64]:
    """Ground truth by brute force. Inputs must be L2-normalized (cosine = dot)."""
    scores = queries @ vectors.T
    return np.argsort(-scores, axis=1)[:, :k]


def ann_recall(approx_ids: NDArray[np.int64], exact_ids: NDArray[np.int64]) -> float:
    """Mean fraction of the true top K that the approximate search returned."""
    hits = [
        len(set(a) & set(e)) / len(e) for a, e in zip(approx_ids, exact_ids, strict=True)
    ]
    return float(np.mean(hits))


def faiss_hnsw_search(
    vectors: NDArray[np.float32],
    queries: NDArray[np.float32],
    k: int,
    *,
    m: int = 32,
    ef_search: int = 64,
) -> NDArray[np.int64]:
    """Build an HNSW index and search it; compare against exact_top_k."""
    lib = require(faiss, "faiss-cpu", "local")
    index = lib.IndexHNSWFlat(vectors.shape[1], m, lib.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = EF_CONSTRUCTION
    index.add(vectors.astype(np.float32))
    index.hnsw.efSearch = ef_search
    _, ids = index.search(queries.astype(np.float32), k)
    return np.asarray(ids)


# endregion
