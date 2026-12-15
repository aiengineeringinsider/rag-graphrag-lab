"""Tests for v2/ch08_query (Chapter 8, Query Understanding and Transformation)."""

import json
from datetime import date

from raglab.query.context import UserContext, contextualize_query
from raglab.query.expansion import (
    SubQuestion,
    generate_sub_questions,
    generate_variants,
    multi_query_retrieve,
)
from raglab.query.multihop import detect_ambiguity, multi_hop_retrieve
from raglab.query.preprocess import preprocess_query
from raglab.query.rewrite import expand_query, rewrite_query
from raglab.query.routing import ROUTES, classify_query, route_query
from raglab.retrieval.fusion import rrf_fuse


def test_preprocess_extracts_identifiers_and_phrases():
    p = preprocess_query('  error  ERR-1042 in "payment gateway" with sso ')
    assert "ERR-1042" in p.identifiers
    assert p.phrases == ["payment gateway"]
    assert "single sign-on" in p.text


def test_classify_rules_and_llm_fallback():
    assert classify_query("what does ERR-1042 mean")[0] == "identifier"
    assert classify_query("compare plan A vs plan B")[0] == "comparison"
    llm = lambda p: json.dumps({"label": "summary", "confidence": 0.9})
    assert classify_query("summarize the incident history", llm)[0] == "summary"
    bad = lambda p: "not json"
    assert classify_query("summarize the incident history", bad)[0] == "factual"
    assert route_query("nonsense") == ROUTES["factual"]


def test_rewrite_drift_guard():
    assert rewrite_query("pto rules", lambda p: "") == "pto rules"
    assert rewrite_query("pto rules", lambda p: "x" * 500) == "pto rules"
    assert (
        rewrite_query("pto rules", lambda p: "paid time off policy")
        == "paid time off policy"
    )


def test_expand_and_rrf():
    assert "reimbursement" in expand_query("refund for laptop")
    assert rrf_fuse([["a", "b"], ["b", "c"]])[0] == "b"


def test_multi_query_keeps_original():
    llm = lambda p: "1. variant one\n2. variant two"
    variants = generate_variants("orig q", llm, n=2)
    assert variants[0] == "orig q" and len(variants) == 3
    retrieve = {"orig q": ["a", "b"], "variant one": ["b"], "variant two": ["b", "c"]}.get
    assert multi_query_retrieve("orig q", llm, retrieve, n=2)[0] == "b"


def test_sub_questions_fallback_and_source_check():
    srcs = ["hr", "it"]
    out = generate_sub_questions(
        "q", lambda p: json.dumps([{"question": "a", "source": "x"}]), srcs
    )
    assert out == [SubQuestion("a", "hr")]
    assert generate_sub_questions("q", lambda p: "nope", srcs) == [SubQuestion("q", "hr")]


def test_contextualize_last_quarter_and_tenant():
    _q, f = contextualize_query("sales last quarter", UserContext("t1"), date(2025, 5, 10))
    assert f["tenant_id"] == "t1"
    assert f["date_range"] == ("2025-01-01", "2025-03-31")


def test_multi_hop_stops_on_done():
    calls = iter(["manager office", "DONE"])
    retrieve = {"q": ["c1"], "manager office": ["c2"]}.get
    ev = multi_hop_retrieve("q", lambda p: next(calls), retrieve)
    assert ev == ["c1", "c2"]


def test_detect_ambiguity():
    res = [
        {"id": "1", "text": "", "score": 0.9, "metadata": {"entity": "Mercury planet"}},
        {"id": "2", "text": "", "score": 0.88, "metadata": {"entity": "Mercury element"}},
        {"id": "3", "text": "", "score": 0.5, "metadata": {"entity": "x"}},
    ]
    assert set(detect_ambiguity(res)) == {"Mercury planet", "Mercury element"}
