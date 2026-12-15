"""In-process models from sentence-transformers (install the ``local`` extra)."""

from __future__ import annotations

from collections.abc import Sequence

from raglab.core.optional import optional_import, require
from raglab.core.types import Vector

st = optional_import("sentence_transformers")  # heavy: imported once, only if installed


class SentenceTransformerEmbedder:
    """``Embedder`` backed by a local sentence-transformers model."""

    def __init__(
        self,
        model: str,
        *,
        query_prefix: str = "",
        document_prefix: str = "",
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        lib = require(st, "sentence-transformers", "local")
        self._model = lib.SentenceTransformer(model, device=device)
        self.name = model
        self.dimension = int(self._model.get_sentence_embedding_dimension() or 0)
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._batch_size = batch_size

    def _encode(self, texts: Sequence[str]) -> list[Vector]:
        rows = self._model.encode(
            list(texts), batch_size=self._batch_size, normalize_embeddings=True
        )
        return [row.tolist() for row in rows]

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return self._encode([self._document_prefix + t for t in texts])

    def embed_query(self, text: str) -> Vector:
        return self._encode([self._query_prefix + text])[0]


class CrossEncoderScorer:
    """``CrossScorer`` backed by a local cross-encoder such as BGE reranker."""

    def __init__(
        self,
        model: str = "BAAI/bge-reranker-base",
        *,
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        lib = require(st, "sentence-transformers", "local")
        self._model = lib.CrossEncoder(model, device=device)
        self._batch_size = batch_size

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        pairs = [(query, p) for p in passages]
        return [float(s) for s in self._model.predict(pairs, batch_size=self._batch_size)]
