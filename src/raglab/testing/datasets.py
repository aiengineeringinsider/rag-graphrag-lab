"""Content-addressed dataset manifests and diffs (Chapter 17)."""

from __future__ import annotations

import hashlib
import json
from typing import Any


# region book: ch17-content-addressed-dataset-manifests
def case_hash(case: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def manifest(cases: list[dict[str, Any]], version: str) -> dict[str, Any]:
    hashes = {c["id"]: case_hash(c) for c in cases}
    whole = hashlib.sha256(
        "".join(f"{k}:{v}" for k, v in sorted(hashes.items())).encode("utf-8")
    ).hexdigest()[:16]
    return {"version": version, "dataset_hash": whole, "cases": hashes, "count": len(cases)}


def diff_manifests(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    a, b = old["cases"], new["cases"]
    return {
        "added": sorted(set(b) - set(a)),
        "removed": sorted(set(a) - set(b)),
        "changed": sorted(k for k in set(a) & set(b) if a[k] != b[k]),
    }


# endregion
