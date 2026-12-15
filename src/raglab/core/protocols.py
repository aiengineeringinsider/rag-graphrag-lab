"""Interfaces that decouple raglab from any model vendor or database.

Every stage depends on these protocols, never on a concrete SDK. Adapters in
``raglab.providers`` and ``raglab.stores`` implement them, and the fakes in
``raglab.providers.fakes`` implement them for tests.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Protocol, Unpack, runtime_checkable

from raglab.core.types import Chunk, Completion, Hit, Message, SamplingParams, Vector

PromptFn = Callable[[str], str]
"""A prompt in, text out. The narrowest LLM dependency a function can take."""

TokenCounter = Callable[[str], int]
Filters = Mapping[str, Any]


# region book: ch13-chat-model
@runtime_checkable
class ChatModel(Protocol):
    """Any chat LLM: hosted, self-hosted, or a test fake."""

    name: str

    def complete(
        self, messages: Sequence[Message], **params: Unpack[SamplingParams]
    ) -> Completion: ...

    def stream(
        self, messages: Sequence[Message], **params: Unpack[SamplingParams]
    ) -> Iterator[str]: ...


# endregion


@runtime_checkable
class Embedder(Protocol):
    """Turns text into dense vectors. Documents and queries may be encoded differently."""

    name: str
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


@runtime_checkable
class VectorStore(Protocol):
    """Stores chunk vectors and answers filtered nearest-neighbour queries."""

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None: ...

    def search(
        self, vector: Vector, k: int, filters: Filters | None = None
    ) -> list[Hit]: ...

    def delete_document(self, doc_id: str) -> int: ...


@runtime_checkable
class Retriever(Protocol):
    """Anything that maps a query to ranked hits."""

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[Hit]: ...


@runtime_checkable
class CrossScorer(Protocol):
    """Scores (query, passage) pairs jointly: cross-encoders, rerank APIs, LLM judges."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


def prompt_fn(
    model: ChatModel, system: str | None = None, **params: Unpack[SamplingParams]
) -> PromptFn:
    """Adapt a chat model to the ``PromptFn`` shape used by single-prompt stages."""

    def call(prompt: str) -> str:
        messages: list[Message] = []
        if system:
            messages.append(Message(role="system", content=system))
        messages.append(Message(role="user", content=prompt))
        return model.complete(messages, **params).text

    return call
