"""ACL pre-filtering and post-checks around retrieval (Chapter 18)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


# region book: ch18-acl-pre-filter-post
def acl_filter(user_id: str, groups: frozenset[str]) -> dict[str, Any]:
    principals = [f"user:{user_id}"] + [f"group:{g}" for g in sorted(groups)]
    return {"acl_allow": {"$in": principals}, "acl_deny": {"$nin": principals}}


def acl_allows(chunk: dict[str, Any], user_id: str, groups: frozenset[str]) -> bool:
    principals = {f"user:{user_id}"} | {f"group:{g}" for g in groups}
    allow, deny = set(chunk.get("acl_allow", [])), set(chunk.get("acl_deny", []))
    return bool(allow & principals) and not (deny & principals)


def secure_retrieve(
    query: str,
    user_id: str,
    groups: frozenset[str],
    search: Callable[[str, dict[str, Any]], list[dict[str, Any]]],
    on_violation: Callable[[dict[str, Any]], None] = lambda c: None,
) -> list[dict[str, Any]]:
    """Pre-filter in the store, post-check every chunk, report any that slipped through."""
    results = search(query, acl_filter(user_id, groups))
    safe = []
    for chunk in results:
        if acl_allows(chunk, user_id, groups):
            safe.append(chunk)
        else:
            on_violation(chunk)  # a filter bug: alert, never return
    return safe


# endregion


# region book: ch18-effective-chunk-access-intersection
SENSITIVE_MARKERS = ("salary", "compensation", "social security", "diagnosis")


def chunk_restrictions(text: str, labels: set[str]) -> dict[str, Any]:
    """Detect chunk-level sensitivity; results only ever narrow access."""
    extra = set(labels)
    lowered = text.lower()
    if any(m in lowered for m in SENSITIVE_MARKERS):
        extra.add("sensitive")
    return {"labels": sorted(extra)}


def chunk_allowed(
    chunk: dict[str, Any],
    user_id: str,
    groups: frozenset[str],
    cleared_labels: frozenset[str],
) -> bool:
    """Document ACL AND every chunk label must be cleared for the user."""
    return (
        acl_allows(chunk, user_id, groups)
        and set(chunk.get("labels", [])) <= cleared_labels
    )


# endregion
