"""Retention rules per data class with legal holds (Chapter 18)."""

from __future__ import annotations

from typing import Any

# region book: ch18-retention-rules-per-data
DAY = 86400
RETENTION = {
    "conversation": 30 * DAY,
    "trace": 14 * DAY,
    "cache": 1 * DAY,
    "audit": 365 * DAY,
    "memory": None,
}  # None: until the user deletes


def expired(record: dict[str, Any], now: float, holds: set[str]) -> bool:
    """A record expires when its class's retention passed and no legal hold covers it."""
    if record.get("hold_id") in holds or record.get("subject_id") in holds:
        return False
    ttl = RETENTION.get(record["data_class"])
    return ttl is not None and now - record["created"] > ttl


def retention_sweep(
    records: list[dict[str, Any]], now: float, holds: set[str]
) -> tuple[list[dict[str, Any]], int]:
    keep = [r for r in records if not expired(r, now, holds)]
    return keep, len(records) - len(keep)


# endregion
