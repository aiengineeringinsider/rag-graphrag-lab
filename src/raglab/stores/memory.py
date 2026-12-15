"""An exact, thread-safe in-memory vector store with metadata filters."""

from __future__ import annotations

import threading
from collections.abc import Sequence

import numpy as np

from raglab.core.protocols import Filters
from raglab.core.types import Chunk, Hit, Vector
from raglab.embeddings.similarity import l2_normalize


def matches(metadata: dict[str, object], filters: Filters | None) -> bool:
    """Equality filters; a list value means "any of" (an IN clause)."""
    if not filters:
        return True
    for key, expected in filters.items():
        value = metadata.get(key)
        if isinstance(expected, list | tuple | set | frozenset):
            if isinstance(value, list | tuple | set | frozenset):
                if not set(value) & set(expected):
                    return False
            elif value not in expected:
                return False
        elif value != expected:
            return False
    return True


class InMemoryVectorStore:
    """Cosine search over normalised vectors. Exact, so also an ANN ground truth."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, Vector] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._chunks)

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        normalised = l2_normalize(vectors)
        with self._lock:
            for chunk, vector in zip(chunks, normalised, strict=True):
                if len(vector) != self.dimension:
                    raise ValueError(
                        f"expected dimension {self.dimension}, got {len(vector)}"
                    )
                self._chunks[chunk.id] = chunk
                self._vectors[chunk.id] = [float(v) for v in vector]

    def search(self, vector: Vector, k: int, filters: Filters | None = None) -> list[Hit]:
        with self._lock:
            ids = [
                cid
                for cid, c in self._chunks.items()
                if matches({**c.metadata, "doc_id": c.doc_id}, filters)
            ]
            if not ids:
                return []
            matrix = np.asarray([self._vectors[i] for i in ids], dtype=np.float32)
        scores = matrix @ l2_normalize(vector)
        order = np.argsort(-scores)[:k]
        return [self._chunks[ids[i]].to_hit(float(scores[i])) for i in order]

    def delete_document(self, doc_id: str) -> int:
        with self._lock:
            doomed = [cid for cid, c in self._chunks.items() if c.doc_id == doc_id]
            for cid in doomed:
                del self._chunks[cid]
                del self._vectors[cid]
        return len(doomed)

    def chunks(self) -> list[Chunk]:
        """A snapshot of every stored chunk, e.g. to build a lexical index alongside."""
        with self._lock:
            return list(self._chunks.values())

    def document_ids(self) -> set[str]:
        with self._lock:
            return {c.doc_id for c in self._chunks.values()}
