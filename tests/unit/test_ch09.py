"""Tests for v2/ch09_hybrid (Chapter 9, Dense, Sparse and Hybrid Retrieval)."""

import asyncio

from raglab.retrieval.hybrid import (
    apply_threshold,
    calibrate_threshold,
    cap_per_document,
    hybrid_candidates,
    merge_results,
    min_max_normalize,
    weighted_fusion,
    z_score_normalize,
)


def test_calibrate_threshold_separates():
    t = calibrate_threshold([0.8, 0.85, 0.9], [0.3, 0.4])
    assert 0.4 < t <= 0.8
    assert apply_threshold([{"score": 0.9}, {"score": 0.1}], t) == [{"score": 0.9}]


def test_hybrid_candidates_timeout_degrades():
    async def dense(q, f, k):
        return [{"id": "d1"}]

    async def sparse(q, f, k):
        await asyncio.sleep(0.5)
        return [{"id": "s1"}]

    out = asyncio.run(hybrid_candidates("q", {}, dense, sparse, timeout_s=0.05))
    assert out == {"dense": [{"id": "d1"}], "bm25": []}


def test_normalizers_and_fusion():
    assert min_max_normalize({"a": 1, "b": 3}) == {"a": 0.0, "b": 1.0}
    assert min_max_normalize({"a": 2}) == {"a": 1.0}
    z = z_score_normalize({"a": 1, "b": 3})
    assert z["a"] == -1.0 and z["b"] == 1.0
    fused = weighted_fusion({"a": 0.9, "b": 0.1}, {"b": 12.0, "c": 3.0}, alpha=0.5)
    assert fused[0][0] in {"a", "b"} and len(fused) == 3


def test_merge_and_cap():
    merged = merge_results(
        {
            "dense": [{"id": "x", "text": ""}, {"id": "y", "text": ""}],
            "bm25": [{"id": "x", "text": ""}],
        },
        ["x", "y"],
    )
    assert merged[0]["found_by"] == {"dense": 1, "bm25": 1}
    items = [{"id": f"d{i}", "text": "", "doc_id": "d"} for i in range(4)]
    items.append({"id": "e0", "text": "", "doc_id": "e"})
    assert len(cap_per_document(items, 2)) == 3
