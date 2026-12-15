"""Ebook v2, Chapter 6: vector databases. No database needed."""

import numpy as np
import pytest

from raglab.index.ann_eval import ann_recall, exact_top_k


def test_exact_search_and_recall_metric():
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(500, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = vectors[:5]
    exact = exact_top_k(queries, vectors, 10)
    assert all(exact[i][0] == i for i in range(5))  # each query finds itself
    assert ann_recall(exact, exact) == 1.0
    degraded = exact.copy()
    degraded[:, -1] = -1
    assert ann_recall(degraded, exact) == pytest.approx(0.9)


def test_faiss_hnsw_reaches_high_recall():
    pytest.importorskip("faiss")
    from raglab.index.ann_eval import faiss_hnsw_search

    rng = np.random.default_rng(2)
    vectors = rng.normal(size=(2000, 32)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = vectors[:50]
    recall = ann_recall(
        faiss_hnsw_search(vectors, queries, 10, ef_search=128),
        exact_top_k(queries, vectors, 10),
    )
    assert recall > 0.9
