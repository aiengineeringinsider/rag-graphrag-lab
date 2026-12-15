"""Attribute-based policies translated into retrieval filters (Chapter 18)."""

from __future__ import annotations

from typing import Any

# region book: ch18-policies-rules-their-translation
CLEARANCE = {"public": 0, "internal": 1, "confidential": 2, "restricted": 3}


def abac_allows(subject: dict[str, Any], resource: dict[str, Any]) -> bool:
    """All rules must pass. Missing resource attributes default to the strictest value."""
    level = CLEARANCE.get(resource.get("classification", "restricted"), 3)
    if level > subject.get("clearance", 0):
        return False
    regions = resource.get("regions")
    if regions and subject.get("country") not in regions and "global" not in regions:
        return False
    return not (
        resource.get("topic") == "compensation"
        and subject.get("employment") == "contractor"
    )


def abac_filter(subject: dict[str, Any]) -> dict[str, Any]:
    """The same rules as a pre-filter for the vector store (Mongo-style operators)."""
    allowed_levels = [
        c for c, lvl in CLEARANCE.items() if lvl <= subject.get("clearance", 0)
    ]
    f = {
        "classification": {"$in": allowed_levels},
        "regions": {"$in": [subject.get("country"), "global"]},
    }
    if subject.get("employment") == "contractor":
        f["topic"] = {"$ne": "compensation"}
    return f


# endregion
