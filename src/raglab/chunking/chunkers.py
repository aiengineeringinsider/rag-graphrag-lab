"""Token-measured chunkers: fixed, recursive, sentence-grouped, and Markdown-aware.

Every size is in tokens of the embedding model's tokenizer, counted with an
injected ``TokenCounter``, because character counts drift from the limit the
embedding model actually enforces.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from raglab.chunking.sentences import split_sentences
from raglab.core.optional import optional_import, require
from raglab.core.protocols import TokenCounter
from raglab.core.tokens import token_counter

tiktoken = optional_import("tiktoken")

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")
_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")


# region book: ch04-token-chunks
def token_chunks(
    text: str, size: int = 400, overlap: int = 50, encoding: str = "cl100k_base"
) -> list[str]:
    """Fixed windows of ``size`` tokens, each sharing ``overlap`` with the last."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")
    enc = require(tiktoken, "tiktoken", "nlp").get_encoding(encoding)
    tokens = enc.encode(text)
    step = size - overlap
    return [
        enc.decode(tokens[start : start + size])
        for start in range(0, max(len(tokens) - overlap, 1), step)
    ]


# endregion


# region book: ch04-recursive
def recursive_chunks(
    text: str,
    size: int = 400,
    overlap: int = 50,
    count_tokens: TokenCounter | None = None,
    separators: Sequence[str] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Split on the coarsest separator that fits, recursing into oversize pieces."""
    count = count_tokens or token_counter()
    if count(text) <= size:
        return [text] if text.strip() else []
    sep, *finer = separators
    pieces = text.split(sep) if sep else list(text)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}{sep}{piece}" if current else piece
        if count(candidate) <= size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = _tail(current, overlap, count) + piece
        if count(piece) > size:  # one piece alone is too big: recurse finer
            chunks.extend(recursive_chunks(piece, size, overlap, count, finer))
            current = ""
    if current.strip():
        chunks.append(current)
    return chunks


# endregion


def _tail(text: str, overlap: int, count: TokenCounter) -> str:
    """The longest suffix of whole words that fits in ``overlap`` tokens."""
    if overlap <= 0:
        return ""
    words = text.split(" ")
    tail: list[str] = []
    while words and count(" ".join([words[-1], *tail])) <= overlap:
        tail.insert(0, words.pop())
    return " ".join(tail) + " " if tail else ""


# region book: ch04-sentence-chunks
def sentence_chunks(
    text: str, max_tokens: int, count_tokens: TokenCounter, overlap_sentences: int = 1
) -> list[str]:
    """Group whole sentences up to ``max_tokens``, repeating the last N as overlap."""
    chunks: list[str] = []
    current: list[str] = []
    for sentence in split_sentences(text):
        if current and count_tokens(" ".join([*current, sentence])) > max_tokens:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


# endregion


@dataclass(frozen=True, slots=True)
class SectionChunk:
    text: str
    section_path: str


def markdown_sections(markdown: str) -> list[tuple[str, str]]:
    """(heading path, body) pairs; heading lines go into the path, not the body."""
    path: list[str] = []
    body: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush() -> None:
        if "".join(body).strip():
            sections.append((" > ".join(path), "\n".join(body).strip()))
        body.clear()

    for line in markdown.splitlines():
        if match := _HEADING.match(line):
            flush()
            level = len(match.group(1))
            path[:] = [*path[: level - 1], match.group(2)]
            continue
        body.append(line)
    flush()
    return sections


# region book: ch04-structure-chunks
def structure_chunks(
    markdown: str, max_tokens: int = 400, count_tokens: TokenCounter | None = None
) -> list[SectionChunk]:
    """Split at headings first; split oversize sections recursively; keep the path."""
    count = count_tokens or token_counter()
    chunks: list[SectionChunk] = []
    for path, body in markdown_sections(markdown):
        for piece in recursive_chunks(body, max_tokens, overlap=40, count_tokens=count):
            # The breadcrumb travels with every piece, so a split section keeps context.
            text = f"{path}\n{piece}" if path else piece
            chunks.append(SectionChunk(text=text, section_path=path))
    return chunks


# endregion
