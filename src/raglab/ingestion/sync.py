"""Watermark-based incremental sync with periodic deletion reconciliation."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol

EPOCH = "1970-01-01T00:00:00Z"
RECONCILE_EVERY_HOURS = 24


@dataclass(frozen=True, slots=True)
class SourceDocument:
    id: str
    modified_at: str  # ISO 8601, sortable as text
    deleted: bool
    payload: Any = None


class Source(Protocol):
    def list_modified_since(self, watermark: str) -> Iterable[SourceDocument]: ...

    def list_all_ids(self) -> Iterable[str]: ...


class Index(Protocol):
    def upsert_document(self, doc_id: str, record: Any) -> None: ...

    def delete_document(self, doc_id: str) -> int: ...

    def document_ids(self) -> set[str]: ...


class SyncState(Protocol):
    def get(self, key: str, default: str) -> str: ...

    def set(self, key: str, value: str) -> None: ...

    def due(self, task: str, every_hours: int) -> bool: ...


@dataclass(frozen=True, slots=True)
class SyncReport:
    upserted: int
    deleted: int
    reconciled: int
    watermark: str


# region book: ch02-sync
def incremental_sync(
    source: Source, index: Index, state: SyncState, parse: Callable[[SourceDocument], Any]
) -> SyncReport:
    """Process changes since the last watermark, then reconcile deletions."""
    watermark = newest = state.get("watermark", EPOCH)
    upserted = deleted = reconciled = 0
    for doc in source.list_modified_since(watermark):  # ordered by modified_at
        if doc.deleted:
            index.delete_document(doc.id)  # tombstone path
            deleted += 1
        else:
            index.upsert_document(doc.id, parse(doc))  # hash-keyed upsert
            upserted += 1
        newest = max(newest, doc.modified_at)
        state.set("watermark", newest)  # durable progress after every document

    # Watermarks miss hard deletes, so reconcile identifiers periodically.
    if state.due("reconcile", every_hours=RECONCILE_EVERY_HOURS):
        for stale_id in index.document_ids() - set(source.list_all_ids()):
            index.delete_document(stale_id)
            reconciled += 1
    return SyncReport(upserted, deleted, reconciled, newest)


# endregion
