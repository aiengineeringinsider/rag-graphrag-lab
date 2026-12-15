"""Updating a GraphRAG index without rebuilding it.

Only changed chunks are re-extracted. Their old provenance is removed first, so a
fact that left the corpus leaves the graph. The graph is then re-clustered (cheap)
and only communities whose membership changed get a new report (expensive).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from raglab.graphrag.communities import Community
from raglab.graphrag.graph_build import KnowledgeGraph

T = TypeVar("T")
FINGERPRINT_CHARS = 16


def chunk_fingerprint(text: str) -> str:
    """Whitespace-insensitive content hash, so reflowed text is not a change."""
    digest = hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()
    return digest[:FINGERPRINT_CHARS]


@dataclass(frozen=True)
class ChunkDiff:
    added: list[str]
    removed: list[str]
    changed: list[str]

    @property
    def to_extract(self) -> list[str]:
        return sorted(self.added + self.changed)

    @property
    def to_retract(self) -> list[str]:
        return sorted(self.removed + self.changed)


def diff_chunks(old: Mapping[str, str], new: Mapping[str, str]) -> ChunkDiff:
    """``old`` and ``new`` map chunk id to fingerprint."""
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    changed = sorted(c for c in set(old) & set(new) if old[c] != new[c])
    return ChunkDiff(added, removed, changed)


# region book: ch21-retract
def remove_chunk_provenance(graph: KnowledgeGraph, chunk_ids: set[str]) -> set[str]:
    """Strip chunks from provenance; drop entities and edges left with none.

    Returns the names of entities that were touched, which seeds the set of
    communities that may need new reports.
    """
    touched: set[str] = set()
    for name in list(graph.entities):
        entity = graph.entities[name]
        if entity.source_ids & chunk_ids:
            touched.add(name)
            entity.source_ids -= chunk_ids
            if not entity.source_ids:
                del graph.entities[name]
    for key in list(graph.edges):
        edge = graph.edges[key]
        gone = key[0] not in graph.entities or key[1] not in graph.entities
        if edge.source_ids & chunk_ids or gone:
            touched |= set(key)
            edge.source_ids -= chunk_ids
            if not edge.source_ids or gone:
                del graph.edges[key]
    return touched


# endregion


def jaccard(a: set[T], b: set[T]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def match_communities(
    old: Sequence[Community[str]], new: Sequence[Community[str]], threshold: float = 0.5
) -> dict[int, int]:
    """Map each new community to the old one at the same level it most resembles."""
    matches: dict[int, int] = {}
    for community in new:
        best, best_score = None, threshold
        for previous in old:
            if previous.level != community.level:
                continue
            score = jaccard(set(community.nodes), set(previous.nodes))
            if score >= best_score:
                best, best_score = previous.id, score
        if best is not None:
            matches[community.id] = best
    return matches


def affected_communities(
    communities: Sequence[Community[str]], touched: set[str]
) -> set[int]:
    """Communities holding a touched entity, plus all their ancestors."""
    by_id = {c.id: c for c in communities}
    hit = {c.id for c in communities if touched & set(c.nodes)}
    for cid in list(hit):
        parent = by_id[cid].parent
        while parent is not None and parent not in hit:
            hit.add(parent)
            parent = by_id[parent].parent
    return hit


# region book: ch21-refresh-plan
def plan_report_refresh(
    old: Sequence[Community[str]], new: Sequence[Community[str]], touched: set[str]
) -> dict[str, list[int]]:
    """Decide, per new community, whether its old report can be reused."""
    matches = match_communities(old, new)
    old_by_id = {c.id: c for c in old}
    dirty = affected_communities(new, touched)
    plan: dict[str, list[int]] = {"reuse": [], "regenerate": []}
    for community in new:
        previous = old_by_id.get(matches.get(community.id, -1))
        same = previous is not None and set(previous.nodes) == set(community.nodes)
        key = "reuse" if same and community.id not in dirty else "regenerate"
        plan[key].append(community.id)
    return plan


# endregion
