"""Sentence segmentation that survives abbreviations and version numbers."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from raglab.core.optional import optional_import

pysbd = optional_import("pysbd")

# Fallback when pysbd is absent: split after terminal punctuation followed by
# whitespace and a capital, unless the token before is a known abbreviation.
_CANDIDATE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")
_ABBREVIATIONS = frozenset(
    {
        "e.g.",
        "i.e.",
        "dr.",
        "mr.",
        "mrs.",
        "ms.",
        "sec.",
        "no.",
        "vs.",
        "etc.",
        "fig.",
        "art.",
        "cl.",
        "inc.",
        "ltd.",
    }
)


@lru_cache(maxsize=1)
def _segmenter() -> Any:
    return pysbd.Segmenter(language="en", clean=False) if pysbd else None


def split_sentences(text: str) -> list[str]:
    """Sentences in order, whitespace-trimmed, empty pieces removed."""
    segmenter = _segmenter()
    if segmenter is not None:
        return [s.strip() for s in segmenter.segment(text) if s.strip()]
    sentences: list[str] = []
    start = 0
    for match in _CANDIDATE.finditer(text):
        last_word = text[start : match.start()].rsplit(maxsplit=1)[-1].lower()
        if last_word in _ABBREVIATIONS:
            continue
        sentences.append(text[start : match.start()].strip())
        start = match.end()
    sentences.append(text[start:].strip())
    return [s for s in sentences if s]
