"""Tests for ebook v2 chapter 19: observability and performance optimisation."""

import asyncio

import pytest

from raglab.observability.caching import (
    EmbeddingCache,
    QueryCache,
    SemanticCache,
    guard_tokens,
    normalise_query,
)
from raglab.observability.metrics import (
    CacheStats,
    RequestUsage,
    RollingRates,
    StageLatency,
    classify_llm_outcome,
    feedback_by_segment,
    request_cost,
    retrieval_outcome,
)
from raglab.observability.optimize import rank_levers
from raglab.observability.perf import AsyncPool, batches, bounded_gather, parallel_retrieve
from raglab.observability.tracing import (
    TraceContext,
    TracedChatModel,
    TracedRetriever,
    Tracer,
    make_traceparent,
    parse_traceparent,
)
from raglab.providers.fakes import FakeChatModel


def test_spans_nest_and_record_errors():
    t = Tracer()
    with t.span("rag.request") as root:
        with t.span("retrieve") as child:
            pass
        with pytest.raises(ValueError), t.span("generate"):
            raise ValueError("boom")
    assert child.parent_id == root.span_id
    assert child.trace_id == root.trace_id
    gen = next(s for s in t.spans if s.name == "generate")
    assert gen.status == "error" and gen.attrs["error.type"] == "ValueError"


class OneHit:
    def retrieve(self, query, k, filters=None):
        return [{"id": "c1", "text": "t", "score": 0.81234}]


def test_traced_retriever_and_llm_attributes():
    t = Tracer()
    TracedRetriever(t, "dense", OneHit()).retrieve("leave policy", 5, {"tenant": "acme"})
    llm = TracedChatModel(t, "anthropic", FakeChatModel(responses=["hi there"]))
    llm.complete([{"role": "user", "content": "x"}], temperature=0)
    r, g = t.spans
    assert r.attrs["retrieval.ids"] == ["c1"] and r.attrs["retrieval.scores"] == [0.8123]
    assert "acme" not in str(r.attrs["retrieval.filter_keys"])
    assert (
        g.attrs["gen_ai.usage.output_tokens"] >= 1
        and g.attrs["gen_ai.system"] == "anthropic"
    )


def test_traceparent_roundtrip_and_rejects_invalid():
    h = make_traceparent("a" * 32, "b" * 16)
    assert parse_traceparent(h) == TraceContext("a" * 32, "b" * 16, True)
    assert parse_traceparent("00-" + "0" * 32 + "-" + "b" * 16 + "-01") is None
    assert parse_traceparent("garbage") is None and parse_traceparent(None) is None


def test_stage_latency_percentiles_and_budget():
    lat = StageLatency()
    for ms in range(1, 101):
        lat.record("rerank", float(ms))
    assert 94 <= lat.percentile("rerank", 95) <= 96
    assert "rerank" in lat.over_budget({"rerank": 50})
    assert lat.over_budget({"rerank": 500}) == {}


def test_request_cost_uses_cached_input_price():
    u = RequestUsage()
    u.add("generate", "large", 10_000, 500, cached_input_tokens=8_000)
    u.add("rewrite", "small", 200, 50)
    cost = request_cost(u)
    expected_large = (2_000 * 3 + 8_000 * 0.3 + 500 * 15) / 1e6
    assert cost["by_model"]["large"] == pytest.approx(expected_large)
    assert u.totals().input_tokens == 10_200


def test_retrieval_outcomes_and_rolling_rates():
    assert retrieval_outcome([], False, 0.3) == "empty"
    assert retrieval_outcome([{"score": 0.1}], False, 0.3) == "low_confidence"
    assert (
        retrieval_outcome(
            [{"score": 0.9, "updated": 0}], False, 0.3, max_age_days=30, now=86400 * 60
        )
        == "stale"
    )
    clock = [0.0]
    rr = RollingRates(window_s=10, clock=lambda: clock[0])
    rr.add("empty")
    clock[0] = 20
    rr.add("ok")
    rr.add("ok")
    assert rr.rates() == {"ok": 1.0}


def test_llm_outcome_classification():
    class ReadTimeout(Exception):  # noqa: N818 (mimics an HTTP client exception name)
        pass

    assert classify_llm_outcome(exc=ReadTimeout()) == "timeout"
    assert classify_llm_outcome(status=429) == "rate_limited"
    assert classify_llm_outcome(status=503) == "provider_error"
    assert classify_llm_outcome(finish_reason="max_tokens") == "truncated"
    assert classify_llm_outcome(valid=False) == "invalid_output"


def test_cache_stats_and_feedback_segments():
    cs = CacheStats()
    for hit in (True, False, True, True):
        cs.record("query", hit)
    assert cs.hit_rate("query") == 0.75 and cs.hit_rate("semantic") == 0.0
    events = (
        [{"segment": "hr", "signal": "down"}] * 3
        + [{"segment": "hr", "signal": "up"}] * 7
        + [{"segment": "it", "signal": "rephrase"}]
    )
    rep = feedback_by_segment(events)
    assert rep["hr"]["down_rate"] == pytest.approx(0.3)
    lo, hi = rep["hr"]["down_ci"]
    assert lo < 0.3 < hi and rep["it"]["rated"] == 0


def test_embedding_cache_skips_known_texts():
    calls = []

    def embed(texts):
        calls.append(list(texts))
        return [[float(len(t))] for t in texts]

    cache = EmbeddingCache("m", "v1")
    cache.embed_many(["a", "bb"], embed)
    out = cache.embed_many(["a", "bb", "ccc"], embed)
    assert calls[-1] == ["ccc"] and len(out) == 3
    assert EmbeddingCache("m", "v2").key("a") != cache.key("a")


def test_query_cache_ttl_and_scope():
    clock = [0.0]
    qc = QueryCache(ttl_s=60, clock=lambda: clock[0])
    k = qc.key("What is PTO?", "acme", {"lang": "en"}, "idx7")
    assert k == qc.key("what is  pto", "acme", {"lang": "en"}, "idx7")
    assert k != qc.key("what is pto", "globex", {"lang": "en"}, "idx7")
    qc.put(k, ["c1"])
    assert qc.get(k) == ["c1"]
    clock[0] = 61
    assert qc.get(k) is None
    assert normalise_query("  Hello, World! ") == "hello world"


def test_semantic_cache_guards_names_and_numbers():
    assert guard_tokens("What is the capital of Germany?") == {"germany"}
    assert guard_tokens("Refund for order 1234") == {"1234"}
    embed = lambda text: [1.0, 0.0]  # every query looks identical to the embedder
    sc = SemanticCache(embed, threshold=0.9)
    assert sc.store(
        "What is the capital of Germany?", "t", "v1", {"text": "Berlin", "validated": True}
    )
    assert not sc.store("x", "t", "v1", {"text": "?", "validated": True, "abstained": True})
    assert (
        sc.lookup("what is the capital of Germany", "t", "v1")["answer"]["text"] == "Berlin"
    )
    assert sc.lookup("What is the capital of France?", "t", "v1") is None
    assert sc.lookup("What is the capital of Germany?", "t", "v2") is None


def test_batches_respect_both_limits():
    out = list(batches(["a b", "c d", "e", "f g h i j"], max_items=2, max_tokens=4))
    assert out == [["a b", "c d"], ["e"], ["f g h i j"]]


def test_bounded_gather_limits_concurrency_and_returns_errors():
    state = {"now": 0, "peak": 0}

    async def work(i):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.01)
        state["now"] -= 1
        if i == 3:
            raise RuntimeError("bad")
        return i

    res = asyncio.run(bounded_gather([lambda i=i: work(i) for i in range(10)], limit=3))
    assert state["peak"] <= 3 and isinstance(res[3], RuntimeError) and res[9] == 9


def test_parallel_retrieve_drops_slow_branch():
    async def fast():
        return [{"id": "d1"}]

    async def slow():
        await asyncio.sleep(1)
        return [{"id": "s1"}]

    out = asyncio.run(parallel_retrieve({"dense": fast, "graph": slow}, deadline_s=0.05))
    assert out["results"] == {"dense": [{"id": "d1"}]} and out["missed"] == ["graph"]


def test_async_pool_reuses_connections():
    async def main():
        made = []

        async def create():
            made.append(object())
            return made[-1]

        pool = AsyncPool(create, size=2)
        for _ in range(5):
            async with pool.connection():
                pass
        return made, pool

    made, pool = asyncio.run(main())
    assert len(made) == 1 and len(pool.wait_ms) == 5


def test_rank_levers_by_goal():
    breakdown = {
        "generate": {"usd": 0.004, "ms": 900},
        "retrieve": {"usd": 0.0001, "ms": 200},
        "rerank": {"ms": 300},
    }
    usd = rank_levers(breakdown, "usd")
    assert usd[0]["lever"].startswith("route simple queries")
    ms = rank_levers(breakdown, "ms")
    assert {r["lever"] for r in ms} == {
        "parallel retrieval branches",
        "smaller or quantised reranker",
    }
