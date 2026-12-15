"""Long-context strategy choice and mixed-modality search with modality slots."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from raglab.core.types import Vector

STUFF_FRACTION = 0.5
REUSE_FOR_CACHING = 20
DOCUMENT_MODE_MULTIPLE = 20


class ContextStrategy(StrEnum):
    STUFF = "stuff"  # send everything
    DOCUMENTS = "documents"  # retrieve whole documents
    CHUNKS = "chunks"  # classic chunk RAG


@dataclass(frozen=True, slots=True)
class ModalItem:
    id: str
    modality: str  # "text" | "image" | "table"
    vector: Vector


# region book: ch11-multimodal
def choose_context_strategy(
    corpus_tokens: int, window: int, reserve: int = 8000, reuse_count: int = 1
) -> ContextStrategy:
    """Stuff small corpora, retrieve documents for medium ones, chunks beyond that."""
    room = window - reserve
    cacheable = corpus_tokens <= room and reuse_count >= REUSE_FOR_CACHING
    if corpus_tokens <= room * STUFF_FRACTION or cacheable:
        return ContextStrategy.STUFF
    if corpus_tokens <= room * DOCUMENT_MODE_MULTIPLE:
        return ContextStrategy.DOCUMENTS
    return ContextStrategy.CHUNKS


def mixed_modality_search(
    query_vec: Vector, items: Sequence[ModalItem], k: int = 6, min_per_modality: int = 1
) -> list[tuple[ModalItem, float]]:
    """Search one shared space; guarantee a slot for each modality that scored well."""
    q = np.asarray(query_vec, dtype=np.float32)
    scored = sorted(
        ((it, float(q @ np.asarray(it.vector, dtype=np.float32))) for it in items),
        key=lambda pair: pair[1],
        reverse=True,
    )
    picked: list[tuple[ModalItem, float]] = []
    for modality in dict.fromkeys(it.modality for it, _ in scored):
        picked += [p for p in scored if p[0].modality == modality][:min_per_modality]
    picked = sorted(picked, key=lambda pair: pair[1], reverse=True)[:k]
    picked += [p for p in scored if p not in picked][: k - len(picked)]
    return sorted(picked, key=lambda pair: pair[1], reverse=True)


# endregion
