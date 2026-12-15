"""Chunk-level language identification with an explicit 'undetermined' result."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from raglab.core.optional import optional_import, require

lingua = optional_import("lingua")
UNDETERMINED = "und"


@lru_cache(maxsize=1)
def _detector() -> Any:
    """Build once: loading every language model takes seconds and ~1 GB."""
    lib = require(lingua, "lingua-language-detector", "nlp")
    return lib.LanguageDetectorBuilder.from_all_languages().build()


# region book: ch03-language
def detect_language(text: str, min_chars: int = 40, min_confidence: float = 0.7) -> str:
    """ISO 639-1 code, or "und" when the text is too short or the model unsure."""
    if len(text) < min_chars:
        return UNDETERMINED
    best = _detector().compute_language_confidence_values(text)[0]
    if best.value < min_confidence:
        return UNDETERMINED
    return str(best.language.iso_code_639_1.name.lower())


# endregion
