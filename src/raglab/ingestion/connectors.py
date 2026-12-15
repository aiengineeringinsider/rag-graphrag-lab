"""Paginated REST ingestion with backoff and a durable cursor."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any, Protocol

import httpx

from raglab.core.retry import retry_call
from raglab.core.types import Metadata
from raglab.providers.http import raise_for_provider

PAGE_SIZE = 100
CURSOR_KEY = "tickets_cursor"


class StateStore(Protocol):
    """Durable key-value state for sync progress (a table, Redis, or a file)."""

    def get(self, key: str) -> str | None: ...

    def set(self, key: str, value: str | None) -> None: ...


# region book: ch02-connector
def fetch_all(
    client: httpx.Client,
    base_url: str,
    state: StateStore,
    *,
    max_attempts: int = 5,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[dict[str, Any]]:
    """Yield records from a cursor-paginated API, resuming from the last cursor."""
    cursor = state.get(CURSOR_KEY)  # None on first run
    while True:
        params: dict[str, str | int] = {"limit": PAGE_SIZE}
        if cursor:
            params["cursor"] = cursor

        def fetch_page(p: dict[str, str | int] = params) -> dict[str, Any]:
            response = client.get(f"{base_url}/tickets", params=p)
            raise_for_provider(response, "helpdesk")  # 429 and 5xx are retryable
            page: dict[str, Any] = response.json()
            return page

        payload = retry_call(fetch_page, attempts=max_attempts, max_delay_s=60, sleep=sleep)
        yield from payload["data"]
        cursor = payload.get("next_cursor")
        state.set(CURSOR_KEY, cursor)  # commit only after the page is yielded
        if not cursor:
            return


def ticket_to_document(ticket: dict[str, Any]) -> tuple[str, str, Metadata]:
    """Render a ticket as (doc_id, text, metadata) with its fields labelled."""
    text = (
        f"Ticket {ticket['id']}: {ticket['subject']}\n"
        f"Status: {ticket['status']}. Priority: {ticket['priority']}.\n"
        f"Product: {ticket['product']}\n\n{ticket['description']}"
    )
    meta = {"updated_at": ticket["updated_at"], "source": "helpdesk"}
    return f"ticket:{ticket['id']}", text, meta


# endregion
