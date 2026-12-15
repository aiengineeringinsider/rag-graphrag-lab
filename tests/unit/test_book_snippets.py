"""Short usage snippets the book prints, kept here so they run in CI."""

from __future__ import annotations

import pytest


def test_embed_with_a_local_model():
    pytest.importorskip("sentence_transformers")
    # region book: ch05-embed-local
    from raglab.core.config import EmbeddingSettings
    from raglab.providers.factory import build_embedder

    # The same code serves a local model or any hosted embedding API:
    # only the settings change (RAGLAB_EMBEDDING__* in production).
    settings = EmbeddingSettings(
        provider="sentence_transformers",
        model="BAAI/bge-base-en-v1.5",
        dimension=768,
        query_prefix="Represent this sentence for searching relevant passages: ",
    )
    embedder = build_embedder(settings)
    doc_vectors = embedder.embed_documents(
        [
            "Annual plans can be refunded within 60 days.",
            "The office is closed on public holidays.",
        ]
    )
    query_vector = embedder.embed_query("How do I get my money back?")
    print(len(query_vector))  # 768 numbers per text
    # endregion
    assert len(doc_vectors) == 2
