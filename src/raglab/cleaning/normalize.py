"""Safe text normalisation that keeps the structure chunkers depend on."""

from __future__ import annotations

import re
import unicodedata

# region book: ch03-normalize
# Control characters excluding tab, newline, and carriage return.
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Ligature codepoints that PDF extraction commonly emits as single glyphs.
LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}
# Hyphenation across a line break, for example "retrie-\nval".
SOFT_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
HORIZONTAL_SPACE = re.compile(r"[ \t]+")
EXTRA_BLANK_LINES = re.compile(r"\n{3,}")
ANY_SPACE = re.compile(r"\s+")


def clean_text(text: str, *, preserve_layout: bool = True) -> str:
    """Normalize text without deleting semantically meaningful characters.

    preserve_layout keeps paragraph breaks, which structure-aware chunkers
    depend on. Collapsing every newline into a space is the most common way
    teams destroy their own chunk boundaries.
    """
    for ligature, replacement in LIGATURES.items():
        text = text.replace(ligature, replacement)
    text = SOFT_HYPHEN_BREAK.sub(r"\1\2", text)  # repair before collapsing space
    text = unicodedata.normalize("NFKC", text)  # folds full-width Latin and similar
    text = CONTROL_CHARS.sub("", text)
    if preserve_layout:
        text = HORIZONTAL_SPACE.sub(" ", text)
        text = EXTRA_BLANK_LINES.sub("\n\n", text)
    else:
        text = ANY_SPACE.sub(" ", text)
    return text.strip()


# endregion
