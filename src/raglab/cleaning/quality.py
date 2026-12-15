"""A quality gate that quarantines chunks instead of silently indexing them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

REQUIRED_METADATA = ("doc_id", "tenant_id", "acl", "source", "content_hash")
MIN_CHARS = 30
MAX_REPLACEMENT_RATIO = 0.01
MIN_ALPHA_RATIO = 0.3
REPLACEMENT_CHAR = "\ufffd"


class ChunkSink(Protocol):
    def upsert(self, chunk: Mapping[str, Any]) -> None: ...


class Quarantine(Protocol):
    def put(self, chunk: Mapping[str, Any], problems: list[str]) -> None: ...


@dataclass(frozen=True, slots=True)
class GateResult:
    indexed: int
    quarantined: int


# region book: ch03-quality
def validate_chunk(chunk: Mapping[str, Any], max_tokens: int = 512) -> list[str]:
    """Return every problem found; an empty list means the chunk may be indexed."""
    text, meta = chunk["text"], chunk["metadata"]
    length = max(len(text), 1)
    problems: list[str] = []
    if len(text.strip()) < MIN_CHARS:
        problems.append("too_short")
    if text.count(REPLACEMENT_CHAR) / length > MAX_REPLACEMENT_RATIO:
        problems.append("encoding_errors")
    if sum(ch.isalpha() for ch in text) / length < MIN_ALPHA_RATIO:
        problems.append("low_alpha_ratio")
    if chunk["token_count"] > max_tokens:
        problems.append("over_token_limit")
    problems += [f"missing_{key}" for key in REQUIRED_METADATA if not meta.get(key)]
    return problems


def quality_gate(
    chunks: Iterable[Mapping[str, Any]], index: ChunkSink, quarantine: Quarantine
) -> GateResult:
    indexed = quarantined = 0
    for chunk in chunks:
        if problems := validate_chunk(chunk):
            quarantine.put(chunk, problems)
            quarantined += 1
        else:
            index.upsert(chunk)
            indexed += 1
    return GateResult(indexed, quarantined)


# endregion
