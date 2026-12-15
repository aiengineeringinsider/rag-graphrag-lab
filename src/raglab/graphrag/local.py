"""GraphRAG local search.

Local search starts from the entities a question names and fans out to their
relations, their communities' reports and the source chunks behind them. One token
budget is split between those sources, as in Microsoft GraphRAG, whose defaults give
half to source text and 15 percent to community reports.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from raglab.core.protocols import PromptFn
from raglab.core.tokens import estimate_tokens
from raglab.embeddings.similarity import cosine_similarity
from raglab.graphrag.communities import Community
from raglab.graphrag.graph_build import KnowledgeGraph
from raglab.graphrag.reports import CommunityReport

Vector = list[float]
EmbedFn = Callable[[str], Vector]
LocalContext = dict[str, list[str]]


# region book: ch22-link-entities
def link_entities(
    question: str, embed: EmbedFn, entity_vectors: Mapping[str, Vector], top_k: int = 10
) -> list[str]:
    """Entities whose description embeddings sit closest to the question."""
    q = embed(question)
    ranked = sorted(
        entity_vectors, key=lambda n: (-cosine_similarity(q, entity_vectors[n]), n)
    )
    return ranked[:top_k]


# endregion


def _fill(rows: Sequence[str], budget: int) -> list[str]:
    kept, used = [], 0
    for row in rows:
        cost = estimate_tokens(row)
        if used + cost > budget:
            break
        kept.append(row)
        used += cost
    return kept


# region book: ch22-local-context
def local_search_context(
    entities: Sequence[str],
    graph: KnowledgeGraph,
    communities: Sequence[Community[str]],
    reports: Mapping[int, CommunityReport],
    chunks: Mapping[str, str],
    *,
    max_tokens: int = 12000,
    text_unit_prop: float = 0.5,
    community_prop: float = 0.15,
) -> LocalContext:
    """Split one budget between reports, entities and relations, and source text."""
    linked = [e for e in entities if e in graph.entities]
    chosen = set(linked)
    # communities: those holding most linked entities first, then by report rating
    hits = []
    for c in communities:
        overlap = len(chosen & set(c.nodes))
        if overlap and c.id in reports:
            hits.append((-overlap, -reports[c.id].rating, c.id))
    report_rows = [reports[cid].as_text() for _, _, cid in sorted(hits)]
    # entities, then their relations ranked by weight
    entity_rows = [f"{n}: {' '.join(graph.entities[n].descriptions)}" for n in linked]
    edges = [e for (a, b), e in graph.edges.items() if a in chosen or b in chosen]
    edges.sort(key=lambda e: (-e.weight, e.source, e.target))
    relation_rows = [
        f"{e.source} -- {e.target}: {'; '.join(e.descriptions)}" for e in edges
    ]
    # chunks: those mentioning the most linked entities first
    counts: dict[str, int] = {}
    for name in linked:
        for cid in graph.entities[name].source_ids:
            counts[cid] = counts.get(cid, 0) + 1
    order = sorted((c for c in counts if c in chunks), key=lambda c: (-counts[c], c))
    text_rows = [f"[{cid}] {chunks[cid]}" for cid in order]
    report_budget = int(max_tokens * community_prop)
    text_budget = int(max_tokens * text_unit_prop)
    graph_budget = max_tokens - report_budget - text_budget
    graph_rows = _fill(entity_rows + relation_rows, graph_budget)
    return {
        "reports": _fill(report_rows, report_budget),
        "entities": [r for r in graph_rows if r in entity_rows],
        "relations": [r for r in graph_rows if r in relation_rows],
        "sources": _fill(text_rows, text_budget),
    }


# endregion


def local_search(question: str, llm: PromptFn, context: LocalContext) -> str:
    sections = [f"## {name}\n" + "\n".join(rows) for name, rows in context.items() if rows]
    return llm(
        "Answer from the data below. Cite source ids in brackets. If the data does not "
        "contain the answer, say so.\n\n"
        + "\n\n".join(sections)
        + f"\n\nQuestion: {question}"
    )
