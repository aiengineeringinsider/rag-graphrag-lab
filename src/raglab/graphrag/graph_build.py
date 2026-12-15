"""Building the knowledge graph.

Parallel relations between the same pair are merged into one weighted edge, and each
entity's many descriptions are summarised into one, as GraphRAG does before it
clusters the graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from raglab.core.protocols import PromptFn
from raglab.graphrag.extraction import Entity, Relation

EdgeKey = tuple[str, str]


@dataclass
class Edge:
    source: str
    target: str
    weight: float
    descriptions: list[str] = field(default_factory=list)
    source_ids: set[str] = field(default_factory=set)


@dataclass
class KnowledgeGraph:
    entities: dict[str, Entity]
    edges: dict[EdgeKey, Edge]

    def adjacency(self) -> dict[str, dict[str, float]]:
        """Undirected weighted adjacency, the input to community detection."""
        adj: dict[str, dict[str, float]] = {name: {} for name in self.entities}
        for (a, b), edge in self.edges.items():
            adj[a][b] = adj[b][a] = edge.weight
        return adj

    def degree(self, name: str) -> int:
        return sum(1 for a, b in self.edges if name in (a, b))

    def neighbours(self, name: str) -> list[str]:
        out = [b for a, b in self.edges if a == name]
        return sorted([*out, *(a for a, b in self.edges if b == name)])


def edge_key(a: str, b: str) -> EdgeKey:
    return (a, b) if a <= b else (b, a)


# region book: ch21-build-graph
def build_graph(entities: dict[str, Entity], relations: list[Relation]) -> KnowledgeGraph:
    """Merge parallel relations: weights add, descriptions and provenance collect."""
    edges: dict[EdgeKey, Edge] = {}
    for rel in relations:
        if rel.source not in entities or rel.target not in entities:
            continue
        key = edge_key(rel.source, rel.target)
        edge = edges.setdefault(key, Edge(key[0], key[1], 0.0))
        edge.weight += rel.weight
        edge.descriptions.append(rel.description)
        edge.source_ids |= rel.source_ids
    return KnowledgeGraph(dict(entities), edges)


def summarize_descriptions(
    graph: KnowledgeGraph, llm: PromptFn, max_words: int = 120
) -> int:
    """Collapse each entity's descriptions to one. Returns the model calls made."""
    calls = 0
    for entity in graph.entities.values():
        unique = list(dict.fromkeys(d.strip() for d in entity.descriptions if d.strip()))
        if len(unique) <= 1:
            entity.descriptions = unique  # nothing to merge: no call
            continue
        listing = "\n".join(f"- {d}" for d in unique)
        reply = llm(
            f"Write one description of {entity.name} ({entity.type}) in at most "
            f"{max_words} words. Keep every fact; resolve contradictions by saying "
            f"which source says what.\n{listing}"
        )
        entity.descriptions = [reply.strip()]
        calls += 1
    return calls


# endregion


def largest_connected_component(graph: KnowledgeGraph) -> set[str]:
    """GraphRAG clusters only the largest component by default (``use_lcc``)."""
    adj = graph.adjacency()
    best: set[str] = set()
    seen: set[str] = set()
    for start in sorted(adj):
        if start in seen:
            continue
        component, stack = {start}, [start]
        while stack:
            for nxt in adj[stack.pop()]:
                if nxt not in component:
                    component.add(nxt)
                    stack.append(nxt)
        seen |= component
        if len(component) > len(best):
            best = component
    return best
