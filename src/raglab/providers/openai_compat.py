"""Chat and embedding adapters for any OpenAI-compatible endpoint.

One adapter covers OpenAI itself and every server that speaks the same
protocol: vLLM, Ollama (``http://localhost:11434/v1``), LM Studio, llama.cpp
server, Together, Groq, and most gateways. Nothing here imports a vendor SDK.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any, Unpack

import httpx

from raglab.core.errors import ConfigurationError
from raglab.core.retry import retry_call
from raglab.core.types import Completion, Message, SamplingParams, Usage, Vector
from raglab.providers.http import iter_sse_data, post_json, raise_for_provider

OPENAI_BASE_URL = "https://api.openai.com/v1"


def _chat_body(
    model: str, messages: Sequence[Message], params: SamplingParams, *, stream: bool
) -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "messages": list(messages), "stream": stream}
    schema = params.get("json_schema")
    for key in ("temperature", "max_tokens", "top_p", "stop", "seed"):
        if key in params:
            body[key] = params[key]
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.get("title", "output"),
                "strict": True,
                "schema": schema,
            },
        }
    return body


class OpenAICompatibleChat:
    """``ChatModel`` over ``POST {base_url}/chat/completions``."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = OPENAI_BASE_URL,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        client: httpx.Client | None = None,
        provider: str = "openai",
    ) -> None:
        self.name = model
        self.provider = provider
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._retries = max_retries
        # Sent per request so an injected client (pooling, tests) still authenticates.
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=timeout_s)

    def complete(
        self, messages: Sequence[Message], **params: Unpack[SamplingParams]
    ) -> Completion:
        body = _chat_body(self.name, messages, params, stream=False)
        payload = retry_call(
            lambda: post_json(
                self._client, self._url, body, provider=self.provider, headers=self._headers
            ),
            attempts=self._retries + 1,
        )
        choice = payload["choices"][0]
        usage = payload.get("usage") or {}
        return Completion(
            text=choice["message"].get("content") or "",
            model=payload.get("model", self.name),
            usage=Usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)),
            finish_reason=choice.get("finish_reason"),
        )

    def stream(
        self, messages: Sequence[Message], **params: Unpack[SamplingParams]
    ) -> Iterator[str]:
        body = _chat_body(self.name, messages, params, stream=True)
        with self._client.stream(
            "POST", self._url, json=body, headers=self._headers
        ) as response:
            if not response.is_success:
                response.read()
                raise_for_provider(response, self.provider)
            for event in iter_sse_data(response.iter_lines()):
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {}).get("content")
                    if delta:
                        yield delta

    def close(self) -> None:
        self._client.close()


class OpenAICompatibleEmbedder:
    """``Embedder`` over ``POST {base_url}/embeddings`` with client-side batching."""

    def __init__(
        self,
        model: str,
        dimension: int,
        *,
        base_url: str = OPENAI_BASE_URL,
        api_key: str | None = None,
        batch_size: int = 64,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        client: httpx.Client | None = None,
        provider: str = "openai",
        query_prefix: str = "",
        document_prefix: str = "",
    ) -> None:
        self.name = model
        self.dimension = dimension
        self.provider = provider
        self._url = base_url.rstrip("/") + "/embeddings"
        self._batch_size = batch_size
        self._retries = max_retries
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=timeout_s)

    def _embed_batch(self, batch: list[str]) -> list[Vector]:
        body: dict[str, object] = {"model": self.name, "input": batch}
        if self.provider == "openai":
            body["dimensions"] = self.dimension  # Matryoshka truncation server-side (Ch 5)
        payload = retry_call(
            lambda: post_json(
                self._client, self._url, body, provider=self.provider, headers=self._headers
            ),
            attempts=self._retries + 1,
        )
        rows = sorted(payload["data"], key=lambda row: row["index"])
        vectors: list[Vector] = [row["embedding"] for row in rows]
        if vectors and len(vectors[0]) != self.dimension:
            # A silent dimension change corrupts the index; fail at the first call.
            raise ConfigurationError(
                f"{self.name} returned {len(vectors[0])} dimensions, "
                f"configured {self.dimension}"
            )
        return vectors

    def _embed(self, texts: Sequence[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed_batch(list(texts[start : start + self._batch_size])))
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return self._embed([self._document_prefix + t for t in texts])

    def embed_query(self, text: str) -> Vector:
        return self._embed([self._query_prefix + text])[0]
