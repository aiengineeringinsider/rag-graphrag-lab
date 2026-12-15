"""Partial JSON parsing and completed-field events while streaming (Chapter 14)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any

from raglab.structured.repair import close_open_json


# region book: ch14-partial-json-parsing-completed
def parse_partial(prefix: str) -> Any:
    """Best-effort parse of a JSON prefix; returns None if nothing usable yet."""
    candidate = prefix.rstrip()
    while candidate:
        try:
            return json.loads(close_open_json(candidate))
        except json.JSONDecodeError:
            pass
        cut = max(candidate.rfind(","), candidate.rfind("{"), candidate.rfind("["))
        if cut < 0:
            return None
        if candidate[cut] in "{[" and cut < len(candidate) - 1:
            candidate = candidate[: cut + 1]
        else:
            candidate = candidate[:cut]
    return None


def stream_fields(chunks: Iterable[str]) -> Iterator[tuple[str, object, bool]]:
    """Yield (field, value, complete). Fields before the last seen key are complete."""
    text, done = "", set()
    for chunk in chunks:
        text += chunk
        obj = parse_partial(text)
        if not isinstance(obj, dict) or not obj:
            continue
        keys = list(obj)
        for key in keys[:-1]:
            if key not in done:
                done.add(key)
                yield key, obj[key], True
        yield keys[-1], obj[keys[-1]], False
    obj = parse_partial(text)
    if isinstance(obj, dict):
        for key in obj:
            if key not in done:
                yield key, obj[key], True


# endregion
