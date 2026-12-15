"""Re-embedding as an idempotent background task (Chapter 20)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from raglab.core.optional import optional_import, require

celery = optional_import("celery")


# region book: ch20-re-embedding-idempotent-background
class TransientError(Exception):
    """Rate limit, timeout, or 5xx: safe to retry."""


def reembed_document(
    document_id: str,
    index_version: str,
    load_chunks: Callable[[str], list[dict[str, Any]]],
    embed: Callable[[list[str]], list[list[float]]],
    save: Callable[[str, str, list[dict[str, Any]]], int],
) -> dict[str, Any]:
    """Pure task body: skip chunks already embedded for this index version."""
    chunks = [
        c for c in load_chunks(document_id) if c.get("index_version") != index_version
    ]
    if not chunks:
        return {"document_id": document_id, "embedded": 0, "skipped": True}
    vectors = embed([c["text"] for c in chunks])
    for chunk, vec in zip(chunks, vectors, strict=False):
        chunk["embedding"], chunk["index_version"] = vec, index_version
    return {
        "document_id": document_id,
        "embedded": save(document_id, index_version, chunks),
        "skipped": False,
    }


def make_celery(broker_url: str, deps: dict[str, Any]) -> Any:
    app = require(celery, "celery", "workers").Celery("rag", broker=broker_url)
    app.conf.update(
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,
        task_routes={"rag.reembed": {"queue": "ingest"}},
    )

    @app.task(  # type: ignore[untyped-decorator]
        name="rag.reembed",
        bind=True,
        autoretry_for=(TransientError,),
        retry_backoff=True,
        retry_jitter=True,
        max_retries=6,
        rate_limit="20/s",
    )
    def reembed(self: Any, document_id: str, index_version: str) -> dict[str, Any]:
        return reembed_document(
            document_id, index_version, deps["load_chunks"], deps["embed"], deps["save"]
        )

    return app


# endregion
