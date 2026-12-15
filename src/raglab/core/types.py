"""Value types shared by every raglab domain.

Retrieval results travel between stages as ``Hit`` dictionaries. A TypedDict
keeps the plain ``hit["score"]`` access that fusion and reranking code relies
on, while giving the type checker the field names and types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, NotRequired, Required, TypedDict

Role = Literal["system", "user", "assistant", "tool"]
Vector = list[float]
Metadata = dict[str, Any]


class Message(TypedDict):
    """One chat message in the provider-neutral format."""

    role: Role
    content: str


class Hit(TypedDict, total=False):
    """A retrieved chunk with its score and provenance."""

    id: Required[str]
    text: Required[str]
    score: float
    doc_id: str
    metadata: Metadata
    found_by: dict[str, int]


class SamplingParams(TypedDict, total=False):
    """Sampling and output controls accepted by every chat model adapter."""

    temperature: float
    max_tokens: int
    top_p: float
    stop: list[str]
    seed: int
    json_schema: NotRequired[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class Usage:
    """Token usage reported by a provider for one call."""

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class Completion:
    """The result of one chat model call."""

    text: str
    model: str
    usage: Usage = field(default_factory=Usage)
    finish_reason: str | None = None


@dataclass(frozen=True, slots=True)
class Chunk:
    """A unit of indexed text with a stable identifier."""

    id: str
    doc_id: str
    text: str
    metadata: Metadata = field(default_factory=dict)

    def to_hit(self, score: float = 0.0) -> Hit:
        return Hit(
            id=self.id,
            doc_id=self.doc_id,
            text=self.text,
            score=score,
            metadata=dict(self.metadata),
        )
