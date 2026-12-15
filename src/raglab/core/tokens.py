"""Token counting with tiktoken when installed and a calibrated estimate otherwise."""

from __future__ import annotations

from functools import lru_cache

from raglab.core.optional import optional_import
from raglab.core.protocols import TokenCounter

tiktoken = optional_import("tiktoken")

CHARS_PER_TOKEN = 4.0
"""English prose averages about four characters per BPE token."""


def estimate_tokens(text: str) -> int:
    """Cheap, dependency-free estimate. Never returns zero for non-empty text."""
    return max(1, round(len(text) / CHARS_PER_TOKEN)) if text else 0


@lru_cache(maxsize=8)
def token_counter(encoding: str = "cl100k_base") -> TokenCounter:
    """Exact counter for ``encoding`` if tiktoken can load it, else the estimate."""
    if tiktoken is None:
        return estimate_tokens
    try:
        enc = tiktoken.get_encoding(encoding)
    except Exception:  # offline machines cannot download the BPE ranks
        return estimate_tokens
    return lambda text: len(enc.encode(text, disallowed_special=()))
