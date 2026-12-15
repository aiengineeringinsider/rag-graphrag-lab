"""The smallest honest RAG system: index, retrieve with a floor, answer or abstain."""

from __future__ import annotations

from collections.abc import Sequence

from raglab.core.protocols import ChatModel, Embedder, Filters, VectorStore
from raglab.core.types import Chunk, Hit, Message

NO_ANSWER = "The provided documents do not contain enough information to answer this."

GROUNDED_SYSTEM_PROMPT = f"""You are a document question answering assistant.

RULES
1. Answer using ONLY the numbered context blocks.
2. Cite every claim with the block number in square brackets, for example [2].
3. If the context does not contain the answer, reply exactly:
   "{NO_ANSWER}"
4. Never use knowledge from outside the context blocks.
5. Keep the answer under 200 words unless the question asks for a list."""


# region book: ch01-index-retrieve
def build_index(chunks: Sequence[Chunk], embedder: Embedder, store: VectorStore) -> int:
    """Embed every chunk in one batched call and upsert them into the store.

    Batching matters: one round trip for 200 chunks costs a few hundred
    milliseconds, 200 sequential calls cost seconds.
    """
    store.upsert(chunks, embedder.embed_documents([c.text for c in chunks]))
    return len(chunks)


def retrieve(
    query: str,
    embedder: Embedder,
    store: VectorStore,
    *,
    top_k: int = 3,
    min_score: float = 0.0,
    filters: Filters | None = None,
) -> list[Hit]:
    """Return the strongest matches above ``min_score``, best first.

    The floor is the abstention hook: when nothing clears it, the caller gets
    an empty list and must refuse rather than pass weak evidence on.
    """
    hits = store.search(embedder.embed_query(query), top_k, filters)
    return [h for h in hits if h.get("score", 0.0) >= min_score]


# endregion


# region book: ch01-grounded
def number_blocks(hits: Sequence[Hit]) -> str:
    """Numbered, delimited blocks: a model cannot cite a source it cannot address."""
    return "\n\n".join(
        f"[{i}] (relevance {h.get('score', 0.0):.3f})\n{h['text'].strip()}"
        for i, h in enumerate(hits, start=1)
    )


def generate_answer(query: str, hits: Sequence[Hit], llm: ChatModel) -> str:
    """Call the generator with a grounded prompt, or abstain when evidence is empty."""
    if not hits:
        return NO_ANSWER
    messages = [
        Message(role="system", content=GROUNDED_SYSTEM_PROMPT),
        Message(
            role="user", content=f"CONTEXT\n{number_blocks(hits)}\n\nQUESTION\n{query}"
        ),
    ]
    return llm.complete(messages, temperature=0.0, max_tokens=400).text.strip()


# endregion
