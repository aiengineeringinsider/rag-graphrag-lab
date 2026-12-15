"""Role-based access control (Chapter 18)."""

from __future__ import annotations

# region book: ch18-roles-mapped-permissions-searchable
ROLE_PERMISSIONS: dict[str, set[str]] = {
    "employee": {"query:handbook", "query:it"},
    "hr_partner": {"query:handbook", "query:hr", "upload:hr"},
    "engineer": {"query:handbook", "query:it", "query:runbooks"},
    "admin": {"query:*", "upload:*", "admin:*"},
}


def can(principal_roles: frozenset[str], permission: str) -> bool:
    action = permission.split(":", 1)[0]
    granted = set().union(*(ROLE_PERMISSIONS.get(r, set()) for r in principal_roles))
    return permission in granted or f"{action}:*" in granted


def searchable_collections(
    principal_roles: frozenset[str], collections: list[str]
) -> list[str]:
    return [c for c in collections if can(principal_roles, f"query:{c}")]


# endregion
