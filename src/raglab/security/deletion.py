"""Lineage-based deletion with verification (Chapter 18)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any


# region book: ch18-lineage-based-deletion-verification
def delete_document(
    doc_id: str,
    deleters: dict[str, Callable[[str], int]],
    verifiers: dict[str, Callable[[str], int]],
) -> dict[str, Any]:
    """Delete derived artefacts in every store, then verify that none remain."""
    started = time.time()
    deleted = {store: delete(doc_id) for store, delete in deleters.items()}
    remaining = {
        store: left for store, count in verifiers.items() if (left := count(doc_id))
    }
    receipt: dict[str, Any] = {
        "doc_id": doc_id,
        "started": started,
        "deleted": deleted,
        "remaining": remaining,
        "verified": not remaining,
    }
    receipt["finished"] = time.time()
    return receipt


# endregion
