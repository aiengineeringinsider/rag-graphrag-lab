"""Backup manifests and restore verification (Chapter 20)."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any


# region book: ch20-backup-manifests-restore-verification
def table_checksum(rows: list[dict[str, Any]], key: str = "id") -> str:
    h = hashlib.sha256()
    for row in sorted(rows, key=lambda r: r[key]):
        h.update(json.dumps(row, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()


def make_manifest(
    tables: dict[str, list[dict[str, Any]]], index_version: str, embed_model: str
) -> dict[str, Any]:
    return {
        "taken_at": time.time(),
        "index_version": index_version,
        "embed_model": embed_model,
        "tables": {
            name: {"rows": len(rows), "checksum": table_checksum(rows)}
            for name, rows in tables.items()
        },
    }


def verify_restore(
    manifest: dict[str, Any],
    restored: dict[str, list[dict[str, Any]]],
    deleted_after_backup: frozenset[str] = frozenset(),
) -> list[str]:
    """Compare a restore with its manifest and check that later deletions were replayed."""
    problems = []
    for name, expected in manifest["tables"].items():
        rows = restored.get(name)
        if rows is None:
            problems.append(f"{name}: missing")
            continue
        if table_checksum(rows) != expected["checksum"]:
            problems.append(
                f"{name}: checksum mismatch ({len(rows)} rows, expected {expected['rows']})"
            )
    docs = {r["id"] for r in restored.get("documents", [])}
    chunk_docs = {r["document_id"] for r in restored.get("chunks", [])}
    if chunk_docs - docs:
        problems.append(f"chunks reference {len(chunk_docs - docs)} missing documents")
    resurrected = (docs | chunk_docs) & set(deleted_after_backup)
    if resurrected:
        problems.append(f"replay deletions for {sorted(resurrected)}")
    return problems


# endregion
