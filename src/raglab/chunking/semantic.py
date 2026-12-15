"""Semantic chunking: cut where consecutive sentences stop being similar."""

from __future__ import annotations

import numpy as np

from raglab.chunking.sentences import split_sentences
from raglab.core.protocols import Embedder

MIN_SENTENCES = 3
EPSILON = 1e-10


# region book: ch04-semantic
def semantic_chunking(
    text: str,
    embedder: Embedder,
    breakpoint_percentile: int = 85,
    min_chunk_chars: int = 200,
    max_chunk_chars: int = 1500,
) -> list[str]:
    """Split on semantic discontinuity rather than on character count.

    Embed every sentence, measure cosine distance between neighbours, and cut
    where the distance exceeds the given percentile. Treat the percentile as a
    tuned parameter: high gives few large chunks, low gives many small ones.
    """
    sentences = split_sentences(text)
    if len(sentences) < MIN_SENTENCES:
        return [text] if text.strip() else []

    vectors = np.asarray(embedder.embed_documents(sentences))  # one batched call
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + EPSILON
    distances = 1.0 - np.sum(vectors[:-1] * vectors[1:], axis=1)
    threshold = float(np.percentile(distances, breakpoint_percentile))

    chunks: list[str] = []
    current, current_len = [sentences[0]], len(sentences[0])
    for distance, sentence in zip(distances, sentences[1:], strict=True):
        crosses_topic = distance > threshold and current_len >= min_chunk_chars
        if crosses_topic or current_len + len(sentence) > max_chunk_chars:
            chunks.append(" ".join(current))
            current, current_len = [sentence], len(sentence)
        else:
            current.append(sentence)
            current_len += len(sentence) + 1
    chunks.append(" ".join(current))
    return chunks


# endregion
