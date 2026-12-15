"""Dense retrieval: embed the query, search the vector store."""

from __future__ import annotations

from raglab.core.protocols import Embedder, Filters, VectorStore
from raglab.core.types import Hit


class DenseRetriever:
    """``Retriever`` over any ``Embedder`` and ``VectorStore`` pair."""

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[Hit]:
        return self.store.search(self.embedder.embed_query(query), k, filters)
