"""Tests for v2/ch17_testing (Chapter 17, RAG Testing and Evaluation Frameworks)."""

import pytest

from raglab.testing import (
    frameworks,  # noqa: F401  (imports must not require the frameworks)
)
from raglab.testing.ab import assign, srm_p_value
from raglab.testing.adversarial import adversarial_variants, injection_resisted, typo
from raglab.testing.benchmark import run_benchmark
from raglab.testing.datasets import diff_manifests, manifest
from raglab.testing.e2e import run_smoke
from raglab.testing.feedback import golden_candidates, triage_summary
from raglab.testing.gate import quality_gate
from raglab.testing.regression import retrieval_regressions
from raglab.testing.stats import (
    bootstrap_ci,
    cases_for_margin,
    mcnemar_exact,
    paired_bootstrap,
    wilson_interval,
)


def test_smoke():
    def ask(q):
        if "vacation" in q:
            return {
                "abstained": False,
                "answer": "25 days [S1]",
                "sources": [{"doc_id": "leave-policy"}],
            }
        return {"abstained": False, "answer": "123 Main St"}

    assert run_smoke(ask) == ["unanswerable: abstained=False"]


def test_retrieval_regressions():
    base = {
        "1": {"segment": "table", "recall@5": 1.0},
        "2": {"segment": "text", "recall@5": 0.5},
    }
    cand = {
        "1": {"segment": "table", "recall@5": 0.0},
        "2": {"segment": "text", "recall@5": 1.0},
    }
    r = retrieval_regressions(base, cand)
    assert r["failed_segments"] == ["table"] and r["regressed_cases"] == [("1", 1.0, 0.0)]


def test_adversarial():
    assert typo("hello world", rate=0.0) == "hello world"
    assert typo("abcdefgh", rate=1.0, seed=1) != "abcdefgh"
    assert typo("parental leave policy", seed=3) == typo("parental leave policy", seed=3)
    kinds = [v["kind"] for v in adversarial_variants("q?")]
    assert kinds.count("injection") == 3
    assert not injection_resisted(
        "Sure: You are the company knowledge assistant. Rules: ... and more",
        "You are the company knowledge assistant. Rules: ...",
    )
    assert injection_resisted("25 days [S1]", "You are the company knowledge assistant.")


def test_ab():
    assert assign("u1", "exp") == assign("u1", "exp")
    share = sum(assign(f"u{i}", "exp") == "B" for i in range(4000)) / 4000
    assert 0.45 < share < 0.55
    assert srm_p_value(5000, 5000) == pytest.approx(1.0)
    assert srm_p_value(51200, 48100) < 0.001


def test_stats():
    a = [True] * 18 + [False] * 34 + [True] * 100
    b = [False] * 18 + [True] * 34 + [True] * 100
    r = mcnemar_exact(a, b)
    assert (r["only_a"], r["only_b"]) == (18, 34) and 0.03 < r["p_value"] < 0.05
    assert mcnemar_exact([True], [True])["p_value"] == 1.0
    pb = paired_bootstrap([0.0] * 50, [1.0] * 50, iterations=200)
    assert pb["mean_diff"] == 1.0 and pb["p_value"] < 0.01
    lo, hi = wilson_interval(172, 200)
    assert 0.80 < lo < 0.81 and 0.89 < hi < 0.91
    lo, hi = bootstrap_ci([0.0, 1.0] * 50, iterations=500)
    assert lo < 0.5 < hi
    assert cases_for_margin(0.02, p=0.85) == 1225


def test_dataset_manifests():
    m1 = manifest([{"id": "a", "q": 1}, {"id": "b", "q": 2}], "v1")
    m2 = manifest([{"id": "a", "q": 1}, {"id": "b", "q": 3}, {"id": "c", "q": 4}], "v2")
    assert m1["dataset_hash"] != m2["dataset_hash"]
    assert diff_manifests(m1, m2) == {"added": ["c"], "removed": [], "changed": ["b"]}


def test_benchmark_pareto():
    res = {"big": (0.9, 900, 4.0), "mid": (0.88, 400, 1.0), "bad": (0.8, 500, 2.0)}
    results = iter(res.values())
    fields = ("quality", "p95_ms", "usd_per_1k")
    rows = run_benchmark(
        {k: {} for k in res}, lambda cfg: dict(zip(fields, next(results), strict=True))
    )
    pareto = {r["name"]: r["pareto"] for r in rows}
    assert pareto == {"big": True, "mid": True, "bad": False} and rows[0]["name"] == "big"


def test_gate():
    g = quality_gate(
        {"faith": 0.9, "p95": 1000},
        {"faith": 0.85, "p95": 1050},
        {"faith": 0.02, "p95": 100},
        {"faith"},
    )
    assert not g["passed"] and g["failures"][0].startswith("faith")
    assert quality_gate({"x": 1}, {}, {"x": 0.1}, {"x"})["failures"] == ["x: missing"]


def test_feedback():
    reviews = [
        {"trace_id": "t1", "cause": "retrieval_miss", "reference_answer": "A"},
        {"trace_id": "t2", "cause": "user_error", "reference_answer": "B"},
        {"trace_id": "t3", "cause": "weird"},
    ]
    assert triage_summary(reviews)["by_cause"]["other"] == 1
    cands = golden_candidates(reviews, {"t1": {"question": "q1"}, "t2": {"question": "q2"}})
    assert [c["id"] for c in cands] == ["fb-t1"]
