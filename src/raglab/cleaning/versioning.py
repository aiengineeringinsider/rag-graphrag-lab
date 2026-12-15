"""Deterministic chunk identifiers and version diffs that re-embed only changes."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

CHUNK_ID_HEX = 32


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class VersionDiff:
    to_embed: dict[str, str]  # chunk_id -> text
    to_delete: set[str]
    unchanged: int


# region book: ch03-versioning
def chunk_id(doc_id: str, position: int, text: str) -> str:
    """Same document, position, and text always give the same identifier."""
    return sha256(f"{doc_id}|{position}|{text}")[:CHUNK_ID_HEX]


def diff_versions(doc_id: str, old_ids: set[str], new_chunks: Sequence[str]) -> VersionDiff:
    """Embed only new chunks, delete vanished ones, keep the rest untouched."""
    new_ids = {chunk_id(doc_id, i, text): text for i, text in enumerate(new_chunks)}
    to_embed = {cid: text for cid, text in new_ids.items() if cid not in old_ids}
    return VersionDiff(
        to_embed=to_embed,
        to_delete=old_ids - new_ids.keys(),
        unchanged=len(new_ids) - len(to_embed),
    )


# endregion
