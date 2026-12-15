"""A permission- and version-aware response cache for validated answers only."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class CacheableAnswer:
    text: str
    abstained: bool
    validated: bool


A = TypeVar("A", bound=CacheableAnswer)


# region book: ch13-cache
def cache_key(
    question: str, scope: str, index_version: str, prompt_version: str, model: str
) -> str:
    """Everything that can change the answer is part of the key, including access scope."""
    norm = " ".join(question.lower().split()).rstrip("?!. ")
    raw = "|".join([norm, scope, index_version, prompt_version, model])
    return hashlib.sha256(raw.encode()).hexdigest()


class ResponseCache(Generic[A]):
    def __init__(
        self, ttl_s: float = 3600, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.ttl, self.clock = ttl_s, clock
        self._store: dict[str, tuple[float, A]] = {}

    def get(self, key: str) -> A | None:
        hit = self._store.get(key)
        if hit is None or self.clock() - hit[0] > self.ttl:
            self._store.pop(key, None)
            return None
        return hit[1]

    def put(self, key: str, response: A) -> bool:
        """Only validated answers that did not abstain are cached."""
        if response.abstained or not response.validated:
            return False
        self._store[key] = (self.clock(), response)
        return True


# endregion
