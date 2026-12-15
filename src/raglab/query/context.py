"""Resolve user and time context into retrieval filters."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any


@dataclass(frozen=True, slots=True)
class UserContext:
    tenant_id: str
    country: str | None = None
    department: str | None = None


def quarter_start(day: date) -> date:
    return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)


# region book: ch08-contextualize
def contextualize_query(
    query: str, user: UserContext, today: date
) -> tuple[str, dict[str, Any]]:
    """Return the query text plus metadata filters derived from context."""
    filters: dict[str, Any] = {"tenant_id": user.tenant_id}  # never taken from the query
    if user.country:
        filters["region"] = [user.country, "global"]
    q = query.lower()
    if "last quarter" in q:
        prev_end = quarter_start(today) - timedelta(days=1)
        filters["date_range"] = (quarter_start(prev_end).isoformat(), prev_end.isoformat())
    if "my " in f" {q}" and user.department:
        query = f"{query} ({user.department} department)"
    return query, filters


# endregion
