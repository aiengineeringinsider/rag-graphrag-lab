"""Multi-vector indexing: text, summary, and hypothetical questions per chunk."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from raglab.core.protocols import Embedder, PromptFn
from raglab.core.types import Chunk, Vector


@dataclass(frozen=True, slots=True)
class Representation:
    chunk_id: str
    kind: str  # "text" | "summary" | "question"
    vector: Vector


# region book: ch11-multivector
def build_multi_vector_index(
    chunks: Sequence[Chunk], llm: PromptFn, embedder: Embedder, n_questions: int = 3
) -> list[Representation]:
    """Index each chunk by its text, a one-line summary, and questions it answers."""
    entries = []
    for c in chunks:
        summary = llm("Summarize this passage in one sentence:\n" + c.text).strip()
        raw_q = llm(
            f"Write {n_questions} questions this passage answers, one per line:\n{c.text}"
        )
        questions = [q.strip() for q in raw_q.splitlines() if q.strip()][:n_questions]
        reps = [
            ("text", c.text),
            ("summary", summary),
            *(("question", q) for q in questions),
        ]
        vectors = embedder.embed_documents([text for _, text in reps])  # one batch
        entries += [
            Representation(c.id, kind, v)
            for (kind, _), v in zip(reps, vectors, strict=True)
        ]
    return entries


def multi_vector_search(
    query_vec: Vector, entries: Sequence[Representation], k: int = 5
) -> list[tuple[str, float]]:
    """Score every representation, keep the best per chunk, return the top k chunks."""
    q = np.asarray(query_vec, dtype=np.float32)
    best: dict[str, float] = {}
    for e in entries:
        s = float(q @ np.asarray(e.vector, dtype=np.float32))
        if s > best.get(e.chunk_id, float("-inf")):
            best[e.chunk_id] = s
    return sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:k]


# endregion
