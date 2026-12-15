"""A versioned, batched embedding cache and an embedding-skew guard."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, MutableMapping

from raglab.core.errors import ConfigurationError
from raglab.core.types import Vector

EmbedBatch = Callable[[list[str]], list[Vector]]


# region book: ch05-cache
class EmbeddingCache:
    """Cache vectors by (embedding spec, exact text). Any key-value store works."""

    def __init__(
        self,
        spec_id: str,
        embed_batch: EmbedBatch,
        store: MutableMapping[str, Vector] | None = None,
        batch_size: int = 64,
    ) -> None:
        self.spec_id = spec_id  # e.g. "nomic-embed-text:v1.5:768:norm"
        self.embed_batch = embed_batch
        self.store: MutableMapping[str, Vector] = {} if store is None else store
        self.batch_size = batch_size
        self.hits = self.misses = 0

    def key(self, text: str) -> str:
        return hashlib.sha256(f"{self.spec_id}\x00{text}".encode()).hexdigest()

    def embed(self, texts: Iterable[str]) -> list[Vector]:
        items = list(texts)
        keys = [self.key(t) for t in items]
        missing = [i for i, k in enumerate(keys) if k not in self.store]
        self.hits += len(items) - len(missing)
        self.misses += len(missing)
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start : start + self.batch_size]
            vectors = self.embed_batch([items[i] for i in batch])  # one call per batch
            for i, vector in zip(batch, vectors, strict=True):
                self.store[keys[i]] = vector
        return [self.store[k] for k in keys]


def assert_same_space(query_spec_id: str, index_spec_ids: set[str]) -> None:
    """Refuse to search an index built in a different embedding space."""
    if index_spec_ids != {query_spec_id}:
        raise ConfigurationError(
            f"embedding skew: query={query_spec_id}, index={sorted(index_spec_ids)}"
        )


# endregion
