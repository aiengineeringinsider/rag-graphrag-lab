"""Sentence-buffered streaming that strips citations to ids never provided."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from raglab.context.citations import CITE

BOUNDARY = re.compile(r"(?<=[.!?])\s")


@dataclass(frozen=True, slots=True)
class StreamEvent:
    event: str  # "sentence" | "done"
    data: str


def _clean(sentence: str, valid_ids: set[str]) -> str:
    def keep(match: re.Match[str]) -> str:
        ids = [i.strip() for i in match.group(1).split(",") if i.strip() in valid_ids]
        return f"[{', '.join(ids)}]" if ids else ""

    return CITE.sub(keep, sentence)


# region book: ch13-streaming
def stream_sentences(tokens: Iterable[str], valid_ids: set[str]) -> Iterator[StreamEvent]:
    """Release whole sentences only, after their citations have been checked."""
    buffer = ""
    for token in tokens:
        buffer += token
        *complete, buffer = BOUNDARY.split(buffer)
        for sentence in complete:
            yield StreamEvent("sentence", _clean(sentence, valid_ids))
    if buffer.strip():
        yield StreamEvent("sentence", _clean(buffer, valid_ids))
    yield StreamEvent("done", "")


def to_sse(events: Iterable[StreamEvent]) -> Iterator[str]:
    for e in events:
        yield f"event: {e.event}\ndata: {json.dumps(e.data)}\n\n"


# endregion
