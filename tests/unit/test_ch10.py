"""Chapter 10: reranking and context selection."""

from datetime import date

import numpy as np

from raglab.rerank.colbert import colbert_rerank, maxsim_score
from raglab.rerank.rerankers import CachedScorer, rerank, should_rerank
from raglab.rerank.selection import (
    compress_chunk,
    diverse_select,
    final_relevance,
    mmr,
    remove_redundant,
    select_top_n,
)

CANDS = [
    {"id": "a", "text": "refund policy"},
    {"id": "b", "text": "shipping"},
    {"id": "c", "text": "refund window 30 days"},
]


class Overlap:
    """A CrossScorer counting shared words; records batch sizes."""

    def __init__(self):
        self.calls = []

    def score(self, query, passages):
        self.calls.append(len(passages))
        return [float(len(set(query.split()) & set(t.split()))) for t in passages]


def test_rerank_batches_and_orders():
    scorer = Overlap()
    out = rerank("refund window", CANDS, scorer, top_n=2, batch_size=1)
    assert [c["id"] for c in out] == ["c", "a"] and scorer.calls == [1, 1, 1]


def test_cached_scorer_hits_cache():
    inner = Overlap()
    cs = CachedScorer(inner)
    texts = [c["text"] for c in CANDS]
    assert cs.score("refund", texts) == cs.score("refund", texts)
    assert inner.calls == [3]


def test_should_rerank():
    assert not should_rerank([{"score": 1}, {"score": 0.1}], "factual")
    assert should_rerank([{"score": 0.5}, {"score": 0.45}], "factual")
    assert not should_rerank([{"score": 0.5}, {"score": 0.45}], "identifier")


def test_colbert_maxsim():
    q = np.eye(2)
    good, bad = np.eye(2), np.array([[1.0, 0.0]])
    assert maxsim_score(q, good) == 2.0
    cands = [{"id": "bad", "text": ""}, {"id": "good", "text": ""}]
    top = colbert_rerank(q, cands, [bad, good], top_n=1)[0]
    assert (top["id"], top["score"]) == ("good", 2.0)


def test_mmr_prefers_novelty():
    docs = np.array([[1, 0], [0.99, 0.141], [0.6, 0.8]], dtype=float)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    assert mmr(np.array([1.0, 0.0]), docs, k=2, lam=0.3) == [0, 2]


def test_selection_helpers():
    c = [
        {"doc_id": "x", "id": "1", "text": ""},
        {"doc_id": "x", "id": "2", "text": ""},
        {"doc_id": "y", "id": "3", "text": ""},
    ]
    assert [i["id"] for i in diverse_select(c, 2)] == ["1", "3"]
    red = remove_redundant(
        [
            {"id": "a", "text": "a b c"},
            {"id": "b", "text": "a b c"},
            {"id": "c", "text": "d e"},
        ]
    )
    assert len(red) == 2
    text = "Refunds take 5 days. The sky is blue. Grass is green. Cats sleep."
    short = compress_chunk(
        "refunds",
        text,
        lambda q, s: float(q in s.lower()),
        keep_ratio=0.25,
        neighbours=False,
    )
    assert short == "Refunds take 5 days."
    assert final_relevance(0.0, date(2025, 1, 1), date(2025, 1, 1)) == 0.55
    rr = [{"id": str(i), "text": "", "score": s} for i, s in enumerate([0.9, 0.85, 0.2])]
    assert len(select_top_n(rr, 3, min_score=0.5)) == 2
    assert select_top_n(rr, 3, min_score=0.95) == []
