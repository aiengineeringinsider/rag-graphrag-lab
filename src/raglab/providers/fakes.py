"""Deterministic stand-ins for models, used by tests, demos, and offline CI.

They implement the same protocols as the real adapters, so a pipeline wired
with fakes exercises exactly the code that runs in production.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Unpack

from raglab.core.tokens import estimate_tokens
from raglab.core.types import Completion, Message, SamplingParams, Usage, Vector

_TOKEN = re.compile(r"[a-z0-9]+")

Responder = Callable[[Sequence[Message]], str]


_BLOCK = re.compile(r"^\[(\d+)\][^\n]*\n(.+?)(?:\n\n|\Z)", re.MULTILINE | re.DOTALL)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def extractive_responder(messages: Sequence[Message]) -> str:
    """Answer with the first sentence of context block [1], cited.

    Gives offline runs of the CLI and demos a grounded, citation-valid answer
    without a model. Prompts with no CONTEXT section get their last line back,
    which makes query condensation an identity.
    """
    with_context = [m["content"] for m in messages if m["content"].startswith("CONTEXT")]
    if not with_context:
        content = messages[-1]["content"].strip() if messages else ""
        return content.splitlines()[-1] if content else ""
    content = with_context[-1]
    block = _BLOCK.search(content.split("CONTEXT", 1)[1])
    if block is None:
        return "I don't know."
    lines = [ln for ln in block.group(2).splitlines() if ln.strip()]
    body = " ".join(lines[1:] if len(lines) > 1 else lines)
    first = _SENTENCE.split(body, maxsplit=1)[0].rstrip(".!?")
    return f"{first} [{block.group(1)}]."


@dataclass
class FakeChatModel:
    """Replays scripted responses, or computes them from the messages.

    ``responses`` is consumed in order and the last one repeats; ``responder``
    takes precedence when given. Every call is recorded in ``calls``.
    """

    responses: Sequence[str] = ("I don't know.",)
    responder: Responder | None = None
    name: str = "fake-chat"
    calls: list[list[Message]] = field(default_factory=list)

    def complete(
        self, messages: Sequence[Message], **params: Unpack[SamplingParams]
    ) -> Completion:
        self.calls.append(list(messages))
        if self.responder is not None:
            text = self.responder(messages)
        else:
            text = self.responses[min(len(self.calls), len(self.responses)) - 1]
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in messages)
        return Completion(
            text=text,
            model=self.name,
            usage=Usage(prompt_tokens, estimate_tokens(text)),
            finish_reason="stop",
        )

    def stream(
        self, messages: Sequence[Message], **params: Unpack[SamplingParams]
    ) -> Iterator[str]:
        text = self.complete(messages, **params).text
        for word in text.split(" "):
            yield word + " "


@dataclass
class HashEmbedder:
    """Feature-hashed bag of words, L2-normalised.

    Texts that share words get similar vectors, which is enough for retrieval
    tests to be meaningful without downloading a model.
    """

    dimension: int = 384
    name: str = "hash-384"

    def _vector(self, text: str) -> Vector:
        vec = [0.0] * self.dimension
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> Vector:
        return self._vector(text)
