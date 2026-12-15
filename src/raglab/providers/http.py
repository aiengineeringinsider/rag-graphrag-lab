"""Shared HTTP plumbing for provider adapters: error mapping and SSE parsing."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx

from raglab.core.errors import ProviderError

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})


def raise_for_provider(response: httpx.Response, provider: str) -> None:
    """Map an HTTP error to ``ProviderError`` with an accurate ``retryable`` flag."""
    if response.is_success:
        return
    try:
        detail = response.json()
    except ValueError:
        detail = response.text[:500]
    raise ProviderError(
        f"{provider} returned {response.status_code}: {detail}",
        provider=provider,
        retryable=response.status_code in RETRYABLE_STATUS,
        status_code=response.status_code,
    )


def post_json(
    client: httpx.Client,
    url: str,
    body: dict[str, Any],
    *,
    provider: str,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """POST a JSON body and return the decoded JSON, mapping transport failures."""
    try:
        response = client.post(url, json=body, headers=headers)
    except httpx.TimeoutException as exc:
        raise ProviderError(
            f"{provider} timed out", provider=provider, retryable=True
        ) from exc
    except httpx.TransportError as exc:
        raise ProviderError(
            f"{provider} unreachable: {exc}", provider=provider, retryable=True
        ) from exc
    raise_for_provider(response, provider)
    payload: dict[str, Any] = response.json()
    return payload


def iter_sse_data(lines: Iterator[str]) -> Iterator[dict[str, Any]]:
    """Yield the JSON payload of each ``data:`` line, stopping at ``[DONE]``."""
    for line in lines:
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if data == "[DONE]":
            return
        if data:
            yield json.loads(data)
