"""Similarity measures, exhaustive top-k, and Matryoshka truncation."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float32]
Measure = Literal["cosine", "dot", "euclidean"]
NORM_FLOOR = 1e-12


# region book: ch05-similarity
def l2_normalize(vectors: ArrayLike) -> FloatArray:
    """Scale each row to unit length. Zero vectors stay zero."""
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, NORM_FLOOR)).astype(np.float32)


def cosine_similarity(q: ArrayLike, d: ArrayLike) -> float:
    qa, da = np.asarray(q, dtype=np.float32), np.asarray(d, dtype=np.float32)
    denominator = float(np.linalg.norm(qa) * np.linalg.norm(da))
    return 0.0 if denominator == 0 else float(np.dot(qa, da) / denominator)


def dot_product(q: ArrayLike, d: ArrayLike) -> float:
    return float(np.dot(np.asarray(q), np.asarray(d)))


def euclidean_distance(q: ArrayLike, d: ArrayLike) -> float:
    return float(np.linalg.norm(np.asarray(q) - np.asarray(d)))


def top_k(
    query: ArrayLike, matrix: ArrayLike, k: int = 5, measure: Measure = "cosine"
) -> list[tuple[int, float]]:
    """Exhaustive search returning (row index, score) pairs, best first."""
    q, m = np.asarray(query, dtype=np.float32), np.asarray(matrix, dtype=np.float32)
    match measure:
        case "cosine":
            scores = l2_normalize(m) @ l2_normalize(q)
        case "dot":
            scores = m @ q
        case "euclidean":
            scores = -np.linalg.norm(m - q, axis=1)  # negate: higher is better
    order = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in order]


# endregion


# region book: ch05-matryoshka
def truncate_embedding(vectors: ArrayLike, dims: int) -> FloatArray:
    """Keep the leading dims of a Matryoshka-trained embedding and renormalize."""
    arr = np.asarray(vectors, dtype=np.float32)
    if dims > arr.shape[-1]:
        raise ValueError("cannot truncate to more dimensions than the vector has")
    return l2_normalize(arr[..., :dims])


# endregion
