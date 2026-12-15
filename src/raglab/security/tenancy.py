"""Tenant routing and runtime isolation assertions (Chapter 18)."""

from __future__ import annotations

import re
from typing import Any

# region book: ch18-one-routing-layer-every
TENANT_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,38}[a-z0-9]$")


class TenantRouter:
    """Maps a tenant to its namespace (pooled, namespaced, or siloed) in one place."""

    def __init__(self, siloed: dict[str, str] | None = None, namespaced: bool = True):
        self.siloed, self.namespaced = siloed or {}, namespaced

    def collection(self, tenant_id: str, base: str) -> tuple[str, dict[str, Any]]:
        """Return (collection name, mandatory filter) for this tenant."""
        if not TENANT_ID.match(tenant_id):
            raise ValueError("invalid tenant id")
        if tenant_id in self.siloed:
            return f"{self.siloed[tenant_id]}/{base}", {}
        if self.namespaced:
            return f"{base}__{tenant_id}", {"tenant_id": tenant_id}
        return base, {"tenant_id": tenant_id}

    def cache_key(self, tenant_id: str, key: str) -> str:
        return f"t:{tenant_id}:{key}"


# endregion


# region book: ch18-runtime-isolation-assertion-every
class IsolationViolationError(RuntimeError):
    pass


def assert_isolated(
    results: list[dict[str, Any]], tenant_id: str, component: str
) -> list[dict[str, Any]]:
    """Raise if any record lacks or mismatches the requesting tenant; never return it."""
    bad = [r.get("id") for r in results if r.get("tenant_id") != tenant_id]
    if bad:
        raise IsolationViolationError(
            f"{component}: {len(bad)} foreign records, e.g. {bad[:3]}"
        )
    return results


# endregion
