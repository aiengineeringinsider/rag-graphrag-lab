"""ColBERT-style late interaction scoring (MaxSim)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from raglab.core.types import Hit

TokenMatrix = NDArray[np.float32]


# region book: ch10-colbert
def maxsim_score(query_tokens: TokenMatrix, doc_tokens: TokenMatrix) -> float:
    """Sum over query tokens of the best-matching document token similarity.

    query_tokens: (Lq, dim), doc_tokens: (Ld, dim), both L2-normalized per row.
    """
    similarities = query_tokens @ doc_tokens.T  # (Lq, Ld)
    return float(similarities.max(axis=1).sum())


def colbert_rerank(
    query_tokens: TokenMatrix,
    candidates: Sequence[Hit],
    doc_tokens: Sequence[TokenMatrix],
    top_n: int = 5,
) -> list[Hit]:
    """Rerank candidates by MaxSim; ``doc_tokens[i]`` belongs to ``candidates[i]``."""
    scored = [
        (c, maxsim_score(query_tokens, t))
        for c, t in zip(candidates, doc_tokens, strict=True)
    ]
    scored.sort(key=lambda cs: cs[1], reverse=True)
    return [Hit(**{**c, "score": s}) for c, s in scored[:top_n]]


# endregion
