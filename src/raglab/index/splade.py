"""Learned sparse vectors (SPLADE) and their dot product."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from raglab.core.optional import optional_import, require

torch = optional_import("torch")
MAX_TOKENS = 512


# region book: ch07-splade
def splade_encode(
    text: str, model: Any, tokenizer: Any, top_n: int = 200
) -> dict[str, float]:
    """Return {term: weight} for the top_n non-zero vocabulary weights."""
    lib = require(torch, "torch", "local")
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    with lib.no_grad():
        logits = model(**inputs).logits[0]  # (tokens, vocab)
    weights = lib.log1p(lib.relu(logits)).max(dim=0).values
    top = lib.topk(weights, k=min(top_n, int((weights > 0).sum())))
    vocab = tokenizer.convert_ids_to_tokens(top.indices.tolist())
    return {term: float(w) for term, w in zip(vocab, top.values.tolist(), strict=True)}


def sparse_dot(query: Mapping[str, float], doc: Mapping[str, float]) -> float:
    return sum(weight * doc.get(term, 0.0) for term, weight in query.items())


# endregion
