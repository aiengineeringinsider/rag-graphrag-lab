"""Batching, bounded concurrency, deadlines, and pools (Chapter 19)."""

from __future__ import annotations

import asyncio
import time as _time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
)
from contextlib import asynccontextmanager
from typing import Any, TypeVar

# region book: ch19-batching-item-count-token
T = TypeVar("T")


def batches(
    items: Iterable[str],
    max_items: int = 128,
    max_tokens: int = 8000,
    count: Callable[[str], int] = lambda t: len(t.split()),
) -> Iterator[list[str]]:
    """Yield batches that respect both limits; an oversized single item goes alone."""
    batch: list[str] = []
    tokens = 0
    for item in items:
        c = count(item)
        if batch and (len(batch) >= max_items or tokens + c > max_tokens):
            yield batch
            batch, tokens = [], 0
        batch.append(item)
        tokens += c
    if batch:
        yield batch


# endregion


# region book: ch19-bounded-concurrency-per-task
async def bounded_gather(
    factories: list[Callable[[], Awaitable[T]]], limit: int = 8, timeout_s: float = 10.0
) -> list[T | Exception]:
    """Run coroutine factories with at most `limit` in flight; failures are returned."""
    sem = asyncio.Semaphore(limit)

    async def run(factory: Callable[[], Awaitable[T]]) -> T | Exception:
        async with sem:
            try:
                return await asyncio.wait_for(factory(), timeout=timeout_s)
            except Exception as exc:  # includes TimeoutError
                return exc

    return await asyncio.gather(*(run(f) for f in factories))


# endregion


# region book: ch19-parallel-branches-deadline-partial
async def parallel_retrieve(
    branches: dict[str, Callable[[], Coroutine[Any, Any, list[dict[str, Any]]]]],
    deadline_s: float = 0.3,
) -> dict[str, Any]:
    """Run all branches; return finished results and the names of branches that missed."""
    tasks = {name: asyncio.create_task(fn()) for name, fn in branches.items()}
    done, pending = await asyncio.wait(tasks.values(), timeout=deadline_s)
    for t in pending:
        t.cancel()
    results: dict[str, list[dict[str, Any]]] = {}
    missed: list[str] = []
    for name, task in tasks.items():
        if task in done and task.exception() is None:
            results[name] = task.result()
        else:
            missed.append(name)
    return {"results": results, "missed": sorted(missed)}


# endregion


# region book: ch19-minimal-async-pool-that
class AsyncPool:
    def __init__(
        self,
        create: Callable[[], Awaitable[object]],
        size: int = 10,
        acquire_timeout_s: float = 2.0,
    ) -> None:
        self.create, self.size, self.timeout = create, size, acquire_timeout_s
        self.idle: asyncio.Queue[object] = asyncio.Queue()
        self.opened = 0
        self.wait_ms: list[float] = []

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[object]:
        start = _time.perf_counter()
        if self.idle.empty() and self.opened < self.size:
            self.opened += 1
            conn = await self.create()
        else:
            conn = await asyncio.wait_for(self.idle.get(), timeout=self.timeout)
        self.wait_ms.append((_time.perf_counter() - start) * 1000)
        try:
            yield conn
        finally:
            self.idle.put_nowait(conn)


# endregion
