"""Document replacement in Qdrant: upsert current chunks, then delete the rest."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from raglab.core.optional import optional_import, require
from raglab.core.types import Metadata, Vector

qdrant_client = optional_import("qdrant_client")


@dataclass(frozen=True, slots=True)
class IndexedChunk:
    chunk_uuid: str
    vector: Vector
    metadata: Metadata


# region book: ch06-qdrant-replace
def replace_document(
    client: Any, collection: str, doc_id: str, chunks: Sequence[IndexedChunk]
) -> None:
    """Upsert a document's current chunks, then delete chunks it no longer has."""
    models = require(qdrant_client, "qdrant-client", "local").models
    points = [
        models.PointStruct(
            id=c.chunk_uuid, vector=c.vector, payload={**c.metadata, "doc_id": doc_id}
        )
        for c in chunks
    ]
    client.upsert(collection_name=collection, points=points, wait=True)
    same_doc = models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
    stale = models.Filter(
        must=[same_doc],
        must_not=[models.HasIdCondition(has_id=[c.chunk_uuid for c in chunks])],
    )
    client.delete(
        collection_name=collection,
        points_selector=models.FilterSelector(filter=stale),
        wait=True,
    )


# endregion
