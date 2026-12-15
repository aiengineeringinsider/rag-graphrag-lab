"""DRIFT-style search.

DRIFT (Microsoft Research, 2024) starts like global search and finishes like local
search. A hypothetical answer picks the most relevant community reports; they yield
a first answer and follow-up questions; each follow-up runs a local search, which can
raise follow-ups of its own, to a fixed depth.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from raglab.core.protocols import PromptFn
from raglab.embeddings.similarity import cosine_similarity
from raglab.graphrag.local import EmbedFn, Vector
from raglab.graphrag.reports import CommunityReport
from raglab.structured.parsing import loads_object

STEP_FORMAT = (
    'Return JSON {"answer": str, "score": int, "follow_ups": [str]} where score is '
    "0 to 100 for how well the answer addresses the question."
)
PRIMER_EXAMPLE_CHARS = 800


@dataclass
class DriftNode:
    question: str
    answer: str
    score: int
    children: list[DriftNode] = field(default_factory=list)

    def walk(self) -> list[DriftNode]:
        nodes = [self]
        for child in self.children:
            nodes.extend(child.walk())
        return nodes


def _step(reply: str, question: str) -> tuple[DriftNode, list[str]]:
    data = loads_object(reply)
    try:
        score = int(data.get("score", 0))
    except (TypeError, ValueError):
        score = 0
    follow_ups = [str(q) for q in data.get("follow_ups", []) if str(q).strip()]
    return DriftNode(question, str(data.get("answer", "")), score), follow_ups


# region book: ch22-drift
def drift_search(
    question: str,
    llm: PromptFn,
    embed: EmbedFn,
    reports: Sequence[CommunityReport],
    report_vectors: Mapping[int, Vector],
    *,
    local: Callable[[str], str],
    top_k: int = 5,
    max_follow_ups: int = 3,
    depth: int = 2,
) -> tuple[str, DriftNode, int]:
    """Returns the final answer, the question tree and the number of model calls."""
    # primer: HyDE. Embed a hypothetical answer, not the bare question.
    example = reports[0].as_text()[:PRIMER_EXAMPLE_CHARS] if reports else ""
    hypothetical = llm(
        "Write a short passage, in the style of this report, that would answer the "
        f"question.\n{example}\nQuestion: {question}"
    )
    target = embed(hypothetical)
    ranked = sorted(
        reports, key=lambda r: -cosine_similarity(target, report_vectors[r.community_id])
    )
    primer = "\n\n".join(r.as_text() for r in ranked[:top_k])
    root, follow_ups = _step(
        llm(f"{primer}\n\nQuestion: {question}\n{STEP_FORMAT}"), question
    )
    calls = 2
    frontier = [(root, q) for q in follow_ups[:max_follow_ups]]
    for _ in range(depth):
        next_frontier = []
        for parent, sub_question in frontier:
            context = local(sub_question)  # a local search context or answer
            child, more = _step(
                llm(f"{context}\n\nQuestion: {sub_question}\n{STEP_FORMAT}"), sub_question
            )
            calls += 1
            parent.children.append(child)
            next_frontier += [(child, q) for q in more[:max_follow_ups]]
        frontier = next_frontier
    nodes = sorted(root.walk(), key=lambda n: -n.score)
    listing = "\n\n".join(f"Q: {n.question}\nA: {n.answer}" for n in nodes if n.answer)
    final = llm(
        "Combine these intermediate answers into one answer to the original question, "
        f"best supported first.\n{listing}\n\nQuestion: {question}"
    )
    return final, root, calls + 1


# endregion
