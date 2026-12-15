"""Ebook v2, Chapter 5: embeddings. No model or database needed."""

import numpy as np
import pytest

from raglab.core.errors import ConfigurationError
from raglab.embeddings.alignment import NOMIC_V15
from raglab.embeddings.benchmark import (
    GoldenQuery,
    benchmark_model,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from raglab.embeddings.cache import EmbeddingCache, assert_same_space
from raglab.embeddings.similarity import (
    cosine_similarity,
    dot_product,
    euclidean_distance,
    l2_normalize,
    top_k,
    truncate_embedding,
)
from raglab.providers.fakes import HashEmbedder


def test_measures_agree_after_normalization():
    rng = np.random.default_rng(0)
    q, matrix = rng.normal(size=8), rng.normal(size=(20, 8)) * rng.uniform(0.5, 5, (20, 1))
    nq, nm = l2_normalize(q), l2_normalize(matrix)
    by_cos = [i for i, _ in top_k(nq, nm, 20, "cosine")]
    by_dot = [i for i, _ in top_k(nq, nm, 20, "dot")]
    by_euc = [i for i, _ in top_k(nq, nm, 20, "euclidean")]
    assert by_cos == by_dot == by_euc
    d = nm[0]
    assert euclidean_distance(nq, d) ** 2 == pytest.approx(
        2 - 2 * cosine_similarity(nq, d), abs=1e-5
    )
    assert dot_product(nq, d) == pytest.approx(cosine_similarity(nq, d), abs=1e-6)


def test_truncation_renormalizes():
    v = truncate_embedding(np.ones((2, 768)), 256)
    assert v.shape == (2, 256) and np.allclose(np.linalg.norm(v, axis=1), 1.0)


def test_ranking_metrics():
    ranked = ["a", "x", "b", "y"]
    assert recall_at_k(ranked, {"a", "b"}, 2) == 0.5
    assert reciprocal_rank(ranked, {"b"}) == pytest.approx(1 / 3)
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 2) == pytest.approx(1.0)


def test_benchmark_with_a_toy_bag_of_words_model():
    chunks = {"c1": "refund money back", "c2": "office holiday closed"}
    golden = [GoldenQuery("money refund", frozenset({"c1"}))]
    result = benchmark_model(HashEmbedder(dimension=64), chunks, golden, k=1)
    assert result.recall_at_k == 1.0 and result.mrr == 1.0


def test_cache_batches_and_reuses():
    calls = []

    def embed_batch(texts):
        calls.append(len(texts))
        return [[float(len(t))] for t in texts]

    cache = EmbeddingCache("m:v1:1:norm", embed_batch, batch_size=2)
    cache.embed(["a", "bb", "ccc"])
    cache.embed(["a", "bb", "dddd"])
    assert calls == [2, 1, 1] and cache.hits == 2 and cache.misses == 4
    assert EmbeddingCache("m:v2:1:norm", embed_batch).key("a") != cache.key("a")


def test_skew_guard_and_prefixes():
    assert_same_space("m:v1", {"m:v1"})
    with pytest.raises(ConfigurationError):
        assert_same_space("m:v2", {"m:v1"})
    assert NOMIC_V15.prepare_query("hi") == "search_query: hi"
    assert NOMIC_V15.prepare_document("hi") == "search_document: hi"
