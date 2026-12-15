"""Tests for v2/ch16_evaluation (Chapter 16, RAG Evaluation and Performance Metrics)."""

import math

import pytest

from raglab.evaluation.agreement import cohen_kappa
from raglab.evaluation.context import context_precision, context_recall, context_utilization
from raglab.evaluation.dataset import GoldenCase, coverage_report
from raglab.evaluation.generation import (
    answer_relevancy,
    citation_accuracy,
    claim_f1,
    groundedness,
    hallucination_rates,
    token_f1,
)
from raglab.evaluation.judge import compare, judge_correctness, win_rate
from raglab.evaluation.ranking import (
    average_precision,
    hit_rate_at_k,
    mean_defined,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_coverage_report():
    cases = [GoldenCase(str(i), "q", "a", query_class="factual") for i in range(25)]
    cases += [GoldenCase("x", "q", None, query_class="comparison")] * 2
    rep = coverage_report(cases)
    assert rep["thin_classes"] == ["comparison"] and rep["duplicate_ids"] == ["x"]
    assert not rep["unanswerable_ok"]


def test_kappa():
    assert cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert abs(cohen_kappa(list("aabb"), list("abab"))) < 1e-9
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_judge_parsing():
    ok = judge_correctness(
        "q", "r", "a", lambda p: 'Sure: {"label": "Partial", "reason": "x"}'
    )
    assert ok["score"] == 0.5
    bad = judge_correctness("q", "r", "a", lambda p: "7/10")
    assert bad["label"] == "unparseable" and bad["score"] is None


def test_pairwise_position_swap():
    always_first = lambda p: "1"
    assert compare("q", "a", "b", always_first) == "tie"
    prefers_b = lambda p: "1" if "Answer 1: B" in p else "2"
    assert compare("q", "A", "B", prefers_b) == "b"
    wr = win_rate(["b", "b", "a", "tie"])
    assert wr["b_win_rate"] == (2 + 0.5) / 4


def test_ranking_metrics():
    ret, rel = ["c4", "c9", "c2", "c7", "c1"], {"c2", "c4", "c8"}
    assert precision_at_k(ret, rel, 5) == 0.4
    assert recall_at_k(ret, rel, 5) == pytest.approx(2 / 3)
    assert hit_rate_at_k(ret, rel, 1) == 1.0
    assert recall_at_k(ret, set(), 5) is None and mean_defined([None, 1.0, 0.0]) == 0.5
    assert reciprocal_rank(["x", "c2"], rel) == 0.5
    assert average_precision(["c4", "c9", "c2"], {"c2", "c4"}) == pytest.approx(
        (1 + 2 / 3) / 2
    )
    ndcg = ndcg_at_k(["c4", "c9", "c2"], {"c2": 2, "c4": 1}, 3)
    assert ndcg == pytest.approx((1 + 3 / 2) / (3 + 1 / math.log2(3)))
    assert ndcg_at_k(["a"], {"a": 2}, 1) == 1.0 and ndcg_at_k(["a"], {}, 3) is None


def test_context_metrics():
    assert context_precision([False, True, False, True]) == 0.5
    assert context_precision([]) is None and context_precision([False]) == 0.0
    assert context_recall(["a", "b", "c", "d"], "a b c", lambda c, ctx: c in ctx) == 0.75
    u = context_utilization(["c1", "c2", "c3", "c4"], {"c1"}, relevant={"c1", "c2"})
    assert u == {"utilization": 0.25, "relevant_utilization": 0.5}


def test_generation_metrics():
    emb = {"q": [1, 0], "g1": [1, 0], "g2": [0, 1]}
    assert answer_relevancy(
        "q", "ans", lambda p: "g1\ng2", lambda t: emb[t]
    ) == pytest.approx(0.5)
    assert token_f1("25 days", "twenty five, 25 days") == pytest.approx(2 * 1 * 0.5 / 1.5)
    assert (
        claim_f1(["25 days", "carry over"], ["25 days", "pro-rated"], lambda a, b: a == b)
        == 0.5
    )
    src = {"S1": "refunds take 10 days", "S2": "shipping is free"}
    sup = lambda claim, ev: claim.split()[0].lower() in ev
    g = groundedness("Refunds are slow [S1]. Shipping costs [S1]. Free stuff.", src, sup)
    assert g["score"] == pytest.approx(1 / 3) and len(g["ungrounded"]) == 2
    c = citation_accuracy("Refunds take [S1, S2]. Shipping free [S2].", src, sup)
    assert c == {"citation_precision": 2 / 3, "citation_recall": 1.0}
    h = hallucination_rates([["supported", "not_found"], ["supported"], []])
    assert (
        h["answers"] == 2
        and h["answer_level"] == 0.5
        and h["claim_level"] == pytest.approx(1 / 3)
    )
