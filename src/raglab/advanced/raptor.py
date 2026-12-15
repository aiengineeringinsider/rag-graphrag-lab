"""RAPTOR: recursively cluster and summarise, then search every level at once."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from raglab.core.protocols import Embedder, TokenCounter
from raglab.core.tokens import estimate_tokens
from raglab.core.types import Chunk, Vector
from raglab.embeddings.similarity import l2_normalize

Matrix = NDArray[np.float32]
MIN_BRANCHING = 2


@dataclass
class TreeNode:
    id: str
    text: str
    level: int
    children: list[str] = field(default_factory=list)
    vector: Vector = field(default_factory=list)


def kmeans(x: Matrix, k: int, iters: int = 25, seed: int = 0) -> NDArray[np.int64]:
    """Spherical k-means on unit vectors; returns a cluster label per row."""
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), size=k, replace=False)]
    labels = np.zeros(len(x), dtype=np.int64)
    for _ in range(iters):
        labels = np.argmax(x @ centers.T, axis=1)
        new = l2_normalize(
            np.stack(
                [
                    x[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
                    for j in range(k)
                ]
            )
        )
        if np.allclose(new, centers):
            break
        centers = new
    return labels


# region book: ch11-raptor
def build_raptor_tree(
    chunks: Sequence[Chunk],
    embedder: Embedder,
    summarize: Callable[[list[str]], str],
    *,
    branching: int = 4,
    max_levels: int = 3,
) -> list[TreeNode]:
    """Return every node, leaves and summaries, each with its level and children."""
    level = [TreeNode(c.id, c.text, 0) for c in chunks]
    tree = list(level)
    for depth in range(1, max_levels + 1):
        _embed(level, embedder)
        if len(level) <= 1:
            break
        k = max(1, -(-len(level) // max(MIN_BRANCHING, branching)))  # ceiling division
        labels = kmeans(np.asarray([n.vector for n in level], dtype=np.float32), k)
        parents = []
        for j in range(k):
            members = [n for n, lab in zip(level, labels, strict=True) if lab == j]
            if members:
                parents.append(
                    TreeNode(
                        f"L{depth}-{j}",
                        summarize([m.text for m in members]),
                        depth,
                        [m.id for m in members],
                    )
                )
        tree += parents
        level = parents
    _embed([n for n in tree if not n.vector], embedder)
    return tree


def collapsed_tree_search(
    query_vec: Vector,
    tree: Sequence[TreeNode],
    budget_tokens: int = 1500,
    count_tokens: TokenCounter = estimate_tokens,
) -> list[TreeNode]:
    """Rank nodes from every level together and fill the token budget."""
    q = l2_normalize(query_vec)
    ranked = sorted(tree, key=lambda n: float(q @ np.asarray(n.vector)), reverse=True)
    picked, used = [], 0
    for node in ranked:
        cost = count_tokens(node.text)
        if used + cost <= budget_tokens:
            picked.append(node)
            used += cost
    return picked


# endregion


def _embed(nodes: Sequence[TreeNode], embedder: Embedder) -> None:
    if not nodes:
        return
    vectors = l2_normalize(embedder.embed_documents([n.text for n in nodes]))
    for node, vector in zip(nodes, vectors, strict=True):
        node.vector = [float(v) for v in vector]
