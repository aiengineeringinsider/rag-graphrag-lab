"""Embedding, retrieval, and semantic caches (Chapter 19)."""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray


# region book: ch19-versioned-embedding-cache-batch
class EmbeddingCache:
    def __init__(
        self,
        model: str,
        version: str,
        store: dict[str, Any] | None = None,
        prefix: str = "",
    ):
        self.model, self.version, self.prefix = model, version, prefix
        self.store = store if store is not None else {}

    def key(self, text: str) -> str:
        h = hashlib.sha256((self.prefix + text).encode("utf-8")).hexdigest()
        return f"emb:{self.model}:{self.version}:{h}"

    def embed_many(
        self, texts: list[str], embed_batch: Callable[[list[str]], list[list[float]]]
    ) -> list[np.ndarray]:
        keys = [self.key(t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self.store]
        if missing:
            vectors = embed_batch([self.prefix + texts[i] for i in missing])
            for i, v in zip(missing, vectors, strict=False):
                self.store[keys[i]] = np.asarray(v, dtype=np.float32).tobytes()
        return [np.frombuffer(self.store[k], dtype=np.float32) for k in keys]


# endregion


# region book: ch19-scoped-retrieval-cache-keyed
def normalise_query(q: str) -> str:
    return re.sub(r"[^\w\s]", "", " ".join(q.lower().split())).strip()


class QueryCache:
    def __init__(self, ttl_s: float = 600, clock: Callable[[], float] = time.time) -> None:
        self.ttl, self.clock = ttl_s, clock
        self.store: dict[str, tuple[float, list[str]]] = {}

    def key(
        self, query: str, scope: str, filters: dict[str, Any], index_version: str
    ) -> str:
        raw = f"{normalise_query(query)}|{scope}|{sorted(filters.items())}|{index_version}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> list[str] | None:
        hit = self.store.get(key)
        if hit and self.clock() - hit[0] <= self.ttl:
            return hit[1]
        self.store.pop(key, None)
        return None

    def put(self, key: str, chunk_ids: list[str]) -> None:
        self.store[key] = (self.clock(), list(chunk_ids))


# endregion


# region book: ch19-semantic-cache-scope-entity
GUARD_TOKENS = re.compile(r"\b(?:\d[\d.,/-]*|[A-Z]{2,}[-_]?\d+|[A-Z][a-z]+)\b")


def guard_tokens(text: str) -> set[str]:
    """Numbers, identifiers, and capitalised names that must match for a hit."""
    words = GUARD_TOKENS.findall(text)
    if words and text.lstrip().startswith(words[0]):
        words = words[1:]  # a sentence-initial capital is not a name
    return {w.lower() for w in words}


class SemanticCache:
    def __init__(self, embed: Callable[[str], list[float]], threshold: float = 0.92):
        self.embed, self.threshold = embed, threshold
        self.entries: list[dict[str, Any]] = []

    def _vec(self, text: str) -> NDArray[np.float64]:
        v = np.asarray(self.embed(normalise_query(text)), dtype=np.float64)
        unit: NDArray[np.float64] = v / (np.linalg.norm(v) + 1e-12)
        return unit

    def lookup(self, query: str, scope: str, index_version: str) -> dict[str, Any] | None:
        q, guards = self._vec(query), guard_tokens(query)
        best, best_sim = None, self.threshold
        for e in self.entries:
            if e["scope"] != scope or e["index_version"] != index_version:
                continue
            sim = float(q @ e["vector"])
            if sim >= best_sim and e["guards"] == guards:
                best, best_sim = e, sim
        return None if best is None else {"answer": best["answer"], "similarity": best_sim}

    def store(
        self, query: str, scope: str, index_version: str, answer: dict[str, Any]
    ) -> bool:
        if not answer.get("validated") or answer.get("abstained"):
            return False
        self.entries.append(
            {
                "vector": self._vec(query),
                "scope": scope,
                "answer": answer,
                "index_version": index_version,
                "guards": guard_tokens(query),
            }
        )
        return True


# endregion
