"""Parent-child chunking: embed small children, return their larger parents."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from raglab.chunking.chunkers import recursive_chunks
from raglab.core.protocols import TokenCounter
from raglab.core.tokens import token_counter

ID_HEX = 24
PARENT_SEPARATORS = ("\n\n\n", "\n\n", "\n", ". ", " ", "")


@dataclass(frozen=True, slots=True)
class ChildChunk:
    """A small, precisely embeddable unit that points back at its parent."""

    content: str
    parent_id: str
    child_id: str
    order: int
    metadata: dict[str, str] = field(default_factory=dict)


# region book: ch04-parent-child
def stable_id(source_uri: str, text: str, position: int) -> str:
    """Content-addressed identifier, which makes re-ingestion idempotent."""
    digest = hashlib.sha256(f"{source_uri}|{position}|{text}".encode()).hexdigest()
    return digest[:ID_HEX]


def parent_child_chunking(
    text: str,
    source_uri: str,
    section_path: str = "",
    *,
    parent_tokens: int = 500,
    child_tokens: int = 100,
    child_overlap: int = 15,
    count_tokens: TokenCounter | None = None,
) -> tuple[dict[str, str], list[ChildChunk]]:
    """Produce a parent lookup table plus the child chunks that get embedded.

    Only children are embedded and searched. At query time the retriever maps
    each hit to its parent, deduplicates parents, and sends the parent text to
    the generator: precision comes from the child, context from the parent.
    """
    count = count_tokens or token_counter()
    parents: dict[str, str] = {}
    children: list[ChildChunk] = []
    meta = {"source_uri": source_uri, "section_path": section_path}
    for p_pos, parent in enumerate(
        recursive_chunks(text, parent_tokens, 0, count, PARENT_SEPARATORS)
    ):
        parent_id = stable_id(source_uri, parent, p_pos)
        parents[parent_id] = parent
        for c_pos, child in enumerate(
            recursive_chunks(parent, child_tokens, child_overlap, count)
        ):
            # The breadcrumb anchors a mid-document chunk to its topic.
            anchored = f"{section_path}\n{child}" if section_path else child
            children.append(
                ChildChunk(
                    anchored, parent_id, stable_id(source_uri, child, c_pos), c_pos, meta
                )
            )
    return parents, children


# endregion
