"""Interactive playground for the book: ``streamlit run apps/playground.py``.

One app replaces the first edition's per-chapter demos. It runs the same
``raglab`` code as the API, with whichever provider ``RAGLAB_*`` configures
(the offline fakes by default), over the sample corpus or files you upload.

Tabs:
  Ask        the Chapter 13 pipeline: condense, retrieve, gate, generate, cite
  Chunking   Chapter 4 strategies side by side on one document
  Retrieval  Chapters 7 to 10: dense, BM25, hybrid, and reranked results
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

import streamlit as st

from raglab.chunking.chunkers import recursive_chunks, sentence_chunks, structure_chunks
from raglab.core.config import load_settings
from raglab.core.protocols import Retriever
from raglab.core.tokens import token_counter
from raglab.core.types import Hit
from raglab.generation.pipeline import RAGPipeline
from raglab.index.bm25 import BM25, InvertedIndex
from raglab.ingestion.indexer import index_paths
from raglab.providers.factory import build_chat_model, build_embedder
from raglab.rerank.rerankers import rerank
from raglab.retrieval.dense import DenseRetriever
from raglab.retrieval.hybrid import HybridRetriever
from raglab.stores.memory import InMemoryVectorStore

SAMPLE_CORPUS = Path(__file__).resolve().parents[1] / "evals" / "corpus"
TENANT, GROUP = "default", "everyone"
SCOPE = {"tenant_id": TENANT, "acl_groups": [GROUP]}


class OverlapScorer:
    """Word-overlap stand-in for a cross-encoder, so reranking works offline."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        terms = set(query.lower().split())
        return [len(terms & set(p.lower().split())) / (len(terms) or 1) for p in passages]


@st.cache_resource(show_spinner="Indexing documents...")
def build_index(folder: str) -> tuple[RAGPipeline, dict[str, Retriever]]:
    settings = load_settings()
    embedder = build_embedder(settings.embedding)
    store = InMemoryVectorStore(embedder.dimension)
    index_paths([Path(folder)], embedder, store, tenant_id=TENANT, acl_groups=[GROUP])
    lexical_index = InvertedIndex()
    for chunk in store.chunks():
        lexical_index.add(chunk.id, chunk.text)
    dense = DenseRetriever(embedder, store)
    lexical = BM25(lexical_index)
    retrievers: dict[str, Retriever] = {
        "Dense": dense,
        "BM25": lexical,
        "Hybrid": HybridRetriever(dense, lexical),
    }
    llm = build_chat_model(settings.llm)
    return RAGPipeline(llm, dense, min_score=settings.score_floor), retrievers


def corpus_folder() -> str:
    uploads = st.sidebar.file_uploader(
        "Upload .md or .txt files (optional)",
        type=["md", "txt"],
        accept_multiple_files=True,
    )
    if not uploads:
        st.sidebar.caption("Using the sample Halden Mutual corpus.")
        return str(SAMPLE_CORPUS)
    folder = Path(tempfile.mkdtemp(prefix="raglab-"))
    for upload in uploads:
        (folder / Path(upload.name).name).write_bytes(upload.getvalue())
    return str(folder)


def show_hits(hits: list[Hit]) -> None:
    for i, hit in enumerate(hits, 1):
        with st.expander(f"[{i}] {hit['id']}  score={hit.get('score', 0.0):.3f}"):
            st.write(hit["text"])


def ask_tab(pipeline: RAGPipeline) -> None:
    question = st.text_input("Question", "How long do I have to report water damage?")
    if st.button("Ask", type="primary") and question:
        result = pipeline.query(question, filters=SCOPE)
        (st.warning if result.abstained else st.success)(result.answer)
        st.caption(f"reason={result.reason}  timings_ms={result.timings_ms}")
        show_hits(result.sources)


def chunking_tab() -> None:
    text = st.text_area(
        "Markdown", (SAMPLE_CORPUS / "claims-handling-guide.md").read_text()
    )
    size = st.slider("Max tokens per chunk", 20, 400, 60)
    count = token_counter()
    columns = st.columns(3)
    strategies = {
        "Recursive": recursive_chunks(text, size, overlap=size // 8),
        "Sentence": sentence_chunks(text, max_tokens=size, count_tokens=count),
        "Structure": [c.text for c in structure_chunks(text, size)],
    }
    for column, (name, chunks) in zip(columns, strategies.items(), strict=True):
        column.subheader(f"{name} ({len(chunks)})")
        for chunk in chunks:
            column.code(chunk, language="markdown")


def retrieval_tab(retrievers: dict[str, Retriever]) -> None:
    query = st.text_input("Query", "adjuster payment approval limit")
    k = st.slider("k", 1, 10, 5)
    use_rerank = st.checkbox("Rerank the top 20 (Chapter 10)")
    for column, (name, retriever) in zip(
        st.columns(len(retrievers)), retrievers.items(), strict=True
    ):
        hits = retriever.retrieve(query, 20 if use_rerank else k, SCOPE)
        if use_rerank:
            hits = rerank(query, hits, OverlapScorer(), top_n=k)
        column.subheader(name)
        with column:
            show_hits(hits)


def main() -> None:
    st.set_page_config(page_title="raglab playground", layout="wide")
    st.title("raglab playground")
    settings = load_settings()
    st.sidebar.write(f"LLM: `{settings.llm.provider}:{settings.llm.model}`")
    st.sidebar.write(
        f"Embeddings: `{settings.embedding.provider}:{settings.embedding.model}`"
    )
    pipeline, retrievers = build_index(corpus_folder())
    ask, chunking, retrieval = st.tabs(["Ask", "Chunking", "Retrieval"])
    with ask:
        ask_tab(pipeline)
    with chunking:
        chunking_tab()
    with retrieval:
        retrieval_tab(retrievers)


main()
