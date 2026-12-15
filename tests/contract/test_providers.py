"""Provider adapters against recorded wire formats, via httpx.MockTransport.

These pin the request each adapter sends and how it reads the reply, so a
refactor cannot silently change what goes over the network.
"""

from __future__ import annotations

import json

import httpx
import pytest

from raglab.core.config import EmbeddingSettings, LLMSettings
from raglab.core.errors import ConfigurationError, ProviderError
from raglab.providers.anthropic import AnthropicChat
from raglab.providers.factory import build_chat_model, build_embedder
from raglab.providers.fakes import FakeChatModel, HashEmbedder
from raglab.providers.openai_compat import OpenAICompatibleChat, OpenAICompatibleEmbedder

MESSAGES = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Hi"},
]


def client_returning(handler):
    sent: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return handler(request)

    return httpx.Client(transport=httpx.MockTransport(record)), sent


def test_openai_compatible_chat_request_and_response():
    reply = {
        "model": "m-2026",
        "choices": [{"message": {"content": "Hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 1},
    }
    client, sent = client_returning(lambda r: httpx.Response(200, json=reply))
    llm = OpenAICompatibleChat(
        "m", base_url="http://llm.local/v1/", api_key="k", client=client
    )
    out = llm.complete(MESSAGES, temperature=0.0, max_tokens=5, json_schema={"title": "X"})
    body = json.loads(sent[0].content)
    assert str(sent[0].url) == "http://llm.local/v1/chat/completions"
    assert sent[0].headers["authorization"] == "Bearer k"
    assert body["messages"] == MESSAGES and body["temperature"] == 0.0
    assert body["response_format"]["json_schema"]["strict"] is True
    assert (out.text, out.model, out.usage.output_tokens) == ("Hello", "m-2026", 1)


def test_openai_compatible_chat_streams_deltas():
    lines = [
        'data: {"choices": [{"delta": {"content": "Hel"}}]}',
        'data: {"choices": [{"delta": {"content": "lo"}}]}',
        "data: [DONE]",
    ]
    client, _ = client_returning(
        lambda r: httpx.Response(200, text="\n\n".join(lines) + "\n\n")
    )
    llm = OpenAICompatibleChat("m", base_url="http://x/v1", client=client)
    assert "".join(llm.stream(MESSAGES)) == "Hello"


@pytest.mark.parametrize(("status", "retryable"), [(429, True), (503, True), (400, False)])
def test_http_errors_map_to_provider_error(status, retryable):
    client, _sent = client_returning(lambda r: httpx.Response(status, json={"error": "x"}))
    llm = OpenAICompatibleChat("m", base_url="http://x/v1", client=client, max_retries=0)
    with pytest.raises(ProviderError) as exc:
        llm.complete(MESSAGES)
    assert exc.value.retryable is retryable and exc.value.status_code == status


def test_retryable_errors_are_retried():
    replies = iter(
        [
            httpx.Response(503, json={}),
            httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}),
        ]
    )
    client, sent = client_returning(lambda r: next(replies))
    llm = OpenAICompatibleChat("m", base_url="http://x/v1", client=client, max_retries=1)
    assert llm.complete(MESSAGES).text == "ok" and len(sent) == 2


def test_anthropic_lifts_system_and_forces_structured_tool():
    reply = {
        "model": "claude-x",
        "content": [{"type": "tool_use", "name": "emit_output", "input": {"a": 1}}],
        "usage": {"input_tokens": 9, "output_tokens": 4},
        "stop_reason": "tool_use",
    }
    client, sent = client_returning(lambda r: httpx.Response(200, json=reply))
    llm = AnthropicChat("claude-x", api_key="secret", base_url="http://a/v1", client=client)
    out = llm.complete(MESSAGES, json_schema={"type": "object"})
    body = json.loads(sent[0].content)
    assert sent[0].headers["x-api-key"] == "secret"
    assert sent[0].headers["anthropic-version"] == "2023-06-01"
    assert body["system"] == "Be brief." and body["messages"] == [MESSAGES[1]]
    assert body["tool_choice"] == {"type": "tool", "name": "emit_output"}
    assert json.loads(out.text) == {"a": 1} and out.usage.input_tokens == 9


def test_embedder_batches_orders_and_checks_dimension():
    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        rows = [
            {"index": i, "embedding": [float(len(t)), 0.0]} for i, t in enumerate(texts)
        ]
        return httpx.Response(200, json={"data": list(reversed(rows))})

    client, sent = client_returning(handler)
    emb = OpenAICompatibleEmbedder(
        "e",
        2,
        base_url="http://x/v1",
        client=client,
        batch_size=2,
        provider="openai_compatible",
        query_prefix="q: ",
    )
    assert emb.embed_documents(["a", "bb", "ccc"]) == [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
    assert len(sent) == 2 and "dimensions" not in json.loads(sent[0].content)
    assert emb.embed_query("x") == [4.0, 0.0]  # the prefix was sent
    wrong = OpenAICompatibleEmbedder("e", 3, base_url="http://x/v1", client=client)
    with pytest.raises(ConfigurationError, match="dimensions"):
        wrong.embed_query("x")


def test_factory_builds_each_provider_and_rejects_missing_keys():
    assert isinstance(build_chat_model(LLMSettings()), FakeChatModel)
    assert isinstance(build_embedder(EmbeddingSettings()), HashEmbedder)
    compat = build_chat_model(
        LLMSettings(provider="openai_compatible", model="m", base_url="http://x/v1")
    )
    assert isinstance(compat, OpenAICompatibleChat)
    with pytest.raises((ConfigurationError, ValueError)):
        build_chat_model(LLMSettings(provider="anthropic", model="m"))
