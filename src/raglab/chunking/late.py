"""Late chunking: pool token embeddings of the whole document per chunk span."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

MAX_CONTEXT_TOKENS = 8192


# region book: ch04-late
def late_chunk(
    document: str, spans: Sequence[tuple[int, int]], model: Any, tokenizer: Any
) -> list[NDArray[np.float32]]:
    """One context-aware, unit-length vector per (start_token, end_token) span.

    ``model`` and ``tokenizer`` are a Hugging Face long-context encoder pair.
    """
    inputs = tokenizer(
        document, return_tensors="pt", truncation=True, max_length=MAX_CONTEXT_TOKENS
    )
    token_embeddings = model(**inputs).last_hidden_state[0].detach().numpy()
    vectors = []
    for start, end in spans:
        pooled = token_embeddings[start:end].mean(axis=0)
        vectors.append(pooled / np.linalg.norm(pooled))
    return vectors


# endregion
