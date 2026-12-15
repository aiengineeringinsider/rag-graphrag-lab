"""Deterministic query preprocessing: normalise, extract identifiers and phrases."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field

ABBREVIATIONS = {"pto": "paid time off", "sso": "single sign-on", "k8s": "kubernetes"}
IDENTIFIER = re.compile(r"\b[A-Z]{2,}[-_]?\d{2,}\b|\b0x[0-9A-Fa-f]+\b")
QUOTED = re.compile(r'"([^"]+)"')
WHITESPACE = re.compile(r"\s+")
MAX_QUERY_CHARS = 1000


@dataclass(frozen=True, slots=True)
class ParsedQuery:
    text: str
    identifiers: list[str] = field(default_factory=list)
    phrases: list[str] = field(default_factory=list)


# region book: ch08-preprocess
def preprocess_query(
    raw: str,
    max_chars: int = MAX_QUERY_CHARS,
    abbreviations: Mapping[str, str] = ABBREVIATIONS,
) -> ParsedQuery:
    """Normalise, cap length, and pull out the parts lexical search must match exactly."""
    text = unicodedata.normalize("NFKC", raw).strip()[:max_chars]
    text = WHITESPACE.sub(" ", text)
    phrases = QUOTED.findall(text)
    identifiers = IDENTIFIER.findall(text)
    words = [abbreviations.get(w.lower(), w) for w in text.split(" ")]
    return ParsedQuery(" ".join(words), identifiers, phrases)


# endregion
