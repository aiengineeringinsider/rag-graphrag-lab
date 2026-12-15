"""Indexing pipeline mechanics: bounded concurrency, versioned aliases, dead letters."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, TypeVar

from raglab.core.types import Vector

T = TypeVar("T")
Record = dict[str, Any]


def batched(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


# region book: ch07-batch-index
async def index_in_batches(
    chunks: Sequence[Record],
    embed: Callable[[list[str]], Awaitable[list[Vector]]],
    write: Callable[[list[Record]], Awaitable[None]],
    *,
    batch_size: int = 64,
    max_concurrency: int = 4,
) -> int:
    """Embed and write chunks in batches, with at most max_concurrency in flight."""
    semaphore = asyncio.Semaphore(max_concurrency)

    async def run(batch: Sequence[Record]) -> int:
        async with semaphore:
            vectors = await embed([c["text"] for c in batch])
            await write([{**c, "vector": v} for c, v in zip(batch, vectors, strict=True)])
            return len(batch)

    results = await asyncio.gather(*(run(b) for b in batched(chunks, batch_size)))
    return sum(results)


# endregion


class IndexStatus(StrEnum):
    BUILDING = "building"
    LIVE = "live"
    ROLLBACK_WINDOW = "rollback-window"
    REJECTED = "rejected"


@dataclass
class IndexVersion:
    spec_id: str
    status: IndexStatus = IndexStatus.BUILDING


class RecallRegressionError(ValueError):
    """A candidate index scored below the live baseline and was not promoted."""


# region book: ch07-registry
@dataclass
class IndexRegistry:
    """Track index versions and the alias queries use. Back it with a database table."""

    versions: dict[str, IndexVersion] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)  # alias -> version name

    def create(self, name: str, spec_id: str) -> None:
        self.versions[name] = IndexVersion(spec_id)

    def promote(
        self, alias: str, name: str, recall: float, baseline: float, tolerance: float = 0.01
    ) -> str | None:
        """Point alias at name only if recall did not regress. Return the old version."""
        if recall + tolerance < baseline:
            self.versions[name].status = IndexStatus.REJECTED
            raise RecallRegressionError(
                f"{name} recall {recall:.3f} below baseline {baseline:.3f}"
            )
        previous = self.aliases.get(alias)
        self.aliases[alias] = name
        self.versions[name].status = IndexStatus.LIVE
        if previous:
            self.versions[previous].status = IndexStatus.ROLLBACK_WINDOW
        return previous

    def resolve(self, alias: str) -> tuple[str, str]:
        name = self.aliases[alias]
        return name, self.versions[name].spec_id


# endregion


class PermanentError(Exception):
    """An error that retrying cannot fix, such as a corrupt or unsupported file."""


@dataclass(frozen=True, slots=True)
class DeadLetter:
    item: Record
    error: str
    attempts: int


# region book: ch07-dead-letter
def process_with_retry(
    item: Record,
    handler: Callable[[Record], None],
    dead_letters: list[DeadLetter],
    *,
    max_attempts: int = 5,
    base_delay: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Run handler(item). Retry transient failures, dead-letter the rest."""
    for attempt in range(1, max_attempts + 1):
        try:
            handler(item)  # must be idempotent: upserts keyed by id
            return True
        except PermanentError as exc:
            dead_letters.append(DeadLetter(item, repr(exc), attempt))
            return False
        except Exception as exc:  # transient: timeouts, throttling, 5xx
            if attempt == max_attempts:
                dead_letters.append(DeadLetter(item, repr(exc), attempt))
                return False
            sleep(base_delay * 2 ** (attempt - 1) * (1 + random.random()))
    return False


# endregion
