"""Redaction before storage and fan-out deletion receipts (Chapter 15)."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

# region book: ch15-redaction-before-storage-fan
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"\+?\d[\d\s().-]{7,}\d")


def redact(text: str) -> str:
    """Remove obvious contact details before text enters long-term memory."""
    return PHONE.sub("[PHONE]", EMAIL.sub("[EMAIL]", text))


def forget_user(user_id: str, deleters: dict[str, Callable[[str], int]]) -> dict[str, Any]:
    """Call every store's deleter; return a receipt with counts and failures."""
    deleted: dict[str, int] = {}
    failed: dict[str, str] = {}
    for store, delete in deleters.items():
        try:
            deleted[store] = delete(user_id)
        except Exception as exc:  # keep going; a partial deletion must be visible
            failed[store] = str(exc)
    return {
        "user_id": user_id,
        "at": time.time(),
        "deleted": deleted,
        "failed": failed,
        "complete": not failed,
    }


def purge_older_than(
    items: dict[str, dict[str, Any]], max_age_s: float, now: float | None = None
) -> int:
    """Retention purge for any store of records with a 'created' timestamp."""
    now = time.time() if now is None else now
    doomed = [k for k, v in items.items() if now - v["created"] > max_age_s]
    for k in doomed:
        del items[k]
    return len(doomed)


# endregion
