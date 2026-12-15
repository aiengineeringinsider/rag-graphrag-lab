"""Near-duplicate detection with MinHash signatures and LSH banding."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from raglab.core.optional import optional_import, require

datasketch = optional_import("datasketch")

NUM_PERM = 128
SHINGLE_WORDS = 5


# region book: ch03-dedup
def shingles(text: str, n: int = SHINGLE_WORDS) -> set[str]:
    """Overlapping word n-grams; the unit MinHash estimates Jaccard over."""
    words = text.lower().split()
    return {" ".join(words[i : i + n]) for i in range(max(1, len(words) - n + 1))}


def minhash(text: str, num_perm: int = NUM_PERM) -> Any:
    signature = require(datasketch, "datasketch", "nlp").MinHash(num_perm=num_perm)
    for shingle in shingles(text):
        signature.update(shingle.encode("utf-8"))
    return signature


def find_near_duplicates(
    docs: Mapping[str, str], threshold: float = 0.85
) -> dict[str, list[str]]:
    """Return {doc_id: [near-duplicate ids]} with estimated Jaccard >= threshold."""
    lsh = require(datasketch, "datasketch", "nlp").MinHashLSH(
        threshold=threshold, num_perm=NUM_PERM
    )
    signatures = {doc_id: minhash(text) for doc_id, text in docs.items()}
    for doc_id, signature in signatures.items():
        lsh.insert(doc_id, signature)
    return {
        doc_id: [other for other in lsh.query(sig) if other != doc_id]
        for doc_id, sig in signatures.items()
    }


# endregion
