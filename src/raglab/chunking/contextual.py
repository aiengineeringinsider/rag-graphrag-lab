"""Contextual retrieval: prepend model-written situating context to each chunk."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from raglab.core.protocols import PromptFn

CONTEXT_PROMPT = """<document>
{document}
</document>
Here is a chunk from the document above:
<chunk>
{chunk}
</chunk>
Write one or two sentences that situate this chunk within the overall document
to improve search retrieval. Mention the document subject and any entities the
chunk refers to implicitly. Answer with the context only."""


@dataclass(frozen=True, slots=True)
class ContextualChunk:
    display_text: str  # what the user and the generator see
    index_text: str  # what is embedded and indexed


# region book: ch04-contextual
def contextualize(
    document: str, chunks: Sequence[str], llm: PromptFn
) -> list[ContextualChunk]:
    """Index each chunk with its situating context; display it unchanged.

    Use a provider with prompt caching: the document prefix is identical for
    every chunk, so cached calls cost a fraction of the first one.
    """
    results = []
    for chunk in chunks:
        context = llm(CONTEXT_PROMPT.format(document=document, chunk=chunk)).strip()
        results.append(
            ContextualChunk(display_text=chunk, index_text=f"{context}\n\n{chunk}")
        )
    return results


# endregion
