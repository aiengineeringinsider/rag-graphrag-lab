"""Chapter 13: LLM generation and grounded responses."""

from dataclasses import dataclass

import pytest

from raglab.core.errors import ProviderError
from raglab.core.types import Completion, Usage
from raglab.generation.cache import ResponseCache, cache_key
from raglab.generation.generate import ABSTAIN, answer_question, synthesize, to_source_refs
from raglab.generation.llm import (
    AllModelsFailedError,
    FallbackChain,
    ModelSpec,
    cascade,
    route_model,
    sampling_for,
    select_model,
)
from raglab.generation.streaming import StreamEvent, stream_sentences, to_sse
from raglab.generation.validate import (
    classify_response,
    fallback,
    supported_only,
    validate_answer,
)
from raglab.providers.fakes import FakeChatModel


def test_select_and_sampling():
    specs = [
        ModelSpec("big", 200_000, 5.0, 15.0, 3000, 0.9),
        ModelSpec("mid", 128_000, 0.4, 1.6, 1100, 0.86, frozenset({"eu"})),
        ModelSpec("tiny", 8_000, 0.1, 0.1, 300, 0.7),
    ]
    need = {"min_window": 32_000, "max_p95_ms": 2000, "max_usd_per_mtok_in": 1.0}
    assert select_model(specs, region="eu", **need).name == "mid"
    assert select_model(specs, region="us", **need) is None
    assert sampling_for("judge")["temperature"] == 0.0
    assert sampling_for("unknown", max_tokens=5) == {"temperature": 0.1, "max_tokens": 5}


class Fake:
    def __init__(self, name, outputs):
        self.name, self.outputs = name, list(outputs)

    def complete(self, messages, **params):
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return Completion(out, self.name, Usage(1, 1), "stop")


def test_fallback_chain():
    busy = lambda: ProviderError("429", provider="a", retryable=True)
    chain = FallbackChain([Fake("a", [busy(), busy()]), Fake("b", ["ok"])], backoff_s=0)
    assert chain.complete([]).text == "ok" and chain.last_used == "b"
    with pytest.raises(AllModelsFailedError):
        FallbackChain([Fake("a", [busy()])], retries_per_model=0, backoff_s=0).complete([])
    bad_request = ProviderError("400", provider="a", retryable=False)
    with pytest.raises(ProviderError) as exc:
        FallbackChain([Fake("a", [bad_request]), Fake("b", ["ok"])], backoff_s=0).complete(
            []
        )
    assert exc.value is bad_request


def test_routing_and_cascade():
    assert route_model("factual", 1, 500) == "small"
    assert route_model("comparison", 1, 500) == "large"
    assert route_model("factual", 1, 50_000) == "large"
    small, large = FakeChatModel(["bad"], name="s"), FakeChatModel(["good"], name="l")
    out, used = cascade([], small, large, lambda a: a == "good")
    assert (out, used) == ("good", "l")


def test_answer_question_gates():
    weak, strong = (
        [{"id": "c", "text": "x", "score": 0.1}],
        [{"id": "c", "text": "x", "score": 0.9}],
    )
    never = FakeChatModel(responder=lambda m: pytest.fail("model must not be called"))
    r = answer_question("q", weak, never)
    assert r.abstained and r.reason == "no_relevant_sources"
    r = answer_question("q", strong, FakeChatModel(responses=["Yes [S1]."]))
    assert not r.abstained and "S1" in r.id_map
    r = answer_question("q", strong, FakeChatModel(responses=[ABSTAIN]))
    assert r.reason == "model_abstained"


def test_source_refs_and_synthesis():
    refs = to_source_refs(
        ["S1", "S1", "S9"], {"S1": {"id": "c1", "text": "abc", "metadata": {"title": "T"}}}
    )
    assert len(refs) == 1 and refs[0].snippet == "abc"
    llm = lambda p: (
        ("NONE" if "doc b" in p else "fact") if p.startswith("Extract") else "final"
    )
    assert synthesize("q", {"a": "doc a", "b": "doc b"}, llm) == "final"
    assert synthesize("q", {"b": "doc b"}, llm) == ABSTAIN


def test_validation_helpers():
    id_map = {"S1": {"id": "c1", "text": "refunds take 10 days"}}
    entails = lambda ev, claim: 1.0 if claim.split()[0].lower() in ev else 0.0
    kept, removed = supported_only("Refunds are slow [S1]. Cats fly [S1].", id_map, entails)
    assert kept == "Refunds are slow [S1]." and removed == ["Cats fly [S1]."]
    assert "finance" in fallback("out_of_scope", scope="finance")
    assert fallback("ambiguous") == "I could not answer this reliably."
    assert classify_response("I can't help with that request.") == "refusal"
    assert classify_response("INSUFFICIENT_EVIDENCE") == "abstention"
    rep = validate_answer("Refunds take time [S1]. Uncited.", id_map)
    assert rep.problems == ["uncited_sentence"] and not rep.passed
    rep = validate_answer("Cats fly [S1].", id_map, entails=entails)
    assert rep.problems == ["unsupported_claim"]


def test_streaming():
    events = list(stream_sentences(["Hello [S1]", ". Bad [S", "9]. End"], {"S1"}))
    sentences = [e.data for e in events if e.event == "sentence"]
    assert sentences == ["Hello [S1].", "Bad .", "End"]
    assert next(to_sse([StreamEvent("done", "")])) == 'event: done\ndata: ""\n\n'


@dataclass(frozen=True)
class Resp:
    abstained: bool
    validated: bool


def test_cache():
    k1 = cache_key("How do I reset?", "t1", "v1", "p1", "m")
    assert k1 == cache_key("how do i  reset", "t1", "v1", "p1", "m")
    assert k1 != cache_key("how do i reset", "t2", "v1", "p1", "m")
    now = [0.0]
    c = ResponseCache(ttl_s=10, clock=lambda: now[0])
    assert not c.put("k", Resp(abstained=True, validated=True))
    assert c.put("k", Resp(abstained=False, validated=True))
    assert c.get("k") == Resp(abstained=False, validated=True)
    now[0] = 11
    assert c.get("k") is None
