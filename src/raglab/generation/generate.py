"""The generation step with its gates, source references, and map-reduce synthesis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from raglab.context.prompts import build_messages, format_sources
from raglab.core.protocols import ChatModel, PromptFn
from raglab.core.types import Hit

ABSTAIN = "INSUFFICIENT_EVIDENCE"
SNIPPET_CHARS = 240


@dataclass(frozen=True, slots=True)
class Generation:
    answer: str
    abstained: bool
    reason: str | None
    id_map: dict[str, Hit]


# region book: ch13-generate
def answer_question(
    question: str, chunks: Sequence[Hit], llm: ChatModel, min_score: float = 0.35
) -> Generation:
    """Retrieval gate, prompt assembly, generation, and an abstention check."""
    usable = [c for c in chunks if c.get("score", 1.0) >= min_score]
    if not usable:
        return Generation(ABSTAIN, abstained=True, reason="no_relevant_sources", id_map={})
    sources, id_map = format_sources(usable)
    answer = llm.complete(build_messages(question, sources), temperature=0.1).text.strip()
    abstained = answer.startswith(ABSTAIN)
    return Generation(answer, abstained, "model_abstained" if abstained else None, id_map)


# endregion


# region book: ch13-source-refs
@dataclass(frozen=True, slots=True)
class SourceRef:
    id: str
    title: str
    url: str | None
    updated: str | None
    snippet: str


@dataclass(frozen=True, slots=True)
class GroundedAnswer:
    answer: str
    sources: list[SourceRef] = field(default_factory=list)
    abstained: bool = False
    trace_id: str = ""


def to_source_refs(cited_ids: Sequence[str], id_map: Mapping[str, Hit]) -> list[SourceRef]:
    refs = []
    for sid in dict.fromkeys(cited_ids):
        if sid in id_map:
            meta = id_map[sid].get("metadata", {})
            refs.append(
                SourceRef(
                    sid,
                    meta.get("title", ""),
                    meta.get("url"),
                    meta.get("updated"),
                    id_map[sid]["text"][:SNIPPET_CHARS],
                )
            )
    return refs


# endregion


NOTE_PROMPT = """Extract only facts relevant to the question from document {doc_id}.
Reply NONE if nothing is relevant.
Question: {question}
{text}"""
REDUCE_PROMPT = """Answer the question from these notes. Keep each fact with its document
id in brackets, and state any conflicts between documents explicitly.
{notes}
Question: {question}"""


# region book: ch13-synthesize
def synthesize(
    question: str, docs: Mapping[str, str], llm: PromptFn, max_workers: int = 4
) -> str:
    """Map: per-document notes with the doc id. Reduce: one answer citing doc ids."""

    def note(item: tuple[str, str]) -> str:
        doc_id, text = item
        out = llm(NOTE_PROMPT.format(doc_id=doc_id, question=question, text=text)).strip()
        return "" if out.upper().startswith("NONE") else f"[{doc_id}] {out}"

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        notes = [n for n in pool.map(note, docs.items()) if n]
    if not notes:
        return ABSTAIN
    return llm(REDUCE_PROMPT.format(notes="\n".join(notes), question=question))


# endregion
