"""Local (entity-centric) graph search with hub filtering and provenance."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

from raglab.graph.store import GraphStore, path_triples

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LinkedEntity:
    name: str
    canonical_name: str


class EntityLinker(Protocol):
    def link(self, text: str, tenant_id: str) -> tuple[list[LinkedEntity], list[str]]: ...


# region book: ch11-local-search
@dataclass
class GraphContext:
    """Graph evidence rendered for a prompt, with provenance preserved."""

    triples: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    source_uris: list[str] = field(default_factory=list)
    seed_entities: list[str] = field(default_factory=list)
    unlinked_entities: list[str] = field(default_factory=list)
    path_count: int = 0

    def render(self, max_triples: int = 40, max_quotes: int = 10) -> str:
        if not self.triples:
            return ""
        lines = [f"ENTITIES: {', '.join(self.seed_entities)}", "RELATIONSHIPS:"]
        lines += [f"  {t}" for t in self.triples[:max_triples]]
        if self.evidence:
            lines += [
                "SUPPORTING QUOTES:",
                *(f'  "{e}"' for e in self.evidence[:max_quotes]),
            ]
        return "\n".join(lines)


class LocalGraphRetriever:
    """Entity-centric retrieval: link entities, then traverse a bounded neighbourhood."""

    def __init__(
        self,
        store: GraphStore,
        linker: EntityLinker,
        *,
        max_hops: int = 2,
        min_confidence: float = 0.5,
        path_limit: int = 120,
    ) -> None:
        self.store, self.linker = store, linker
        self.max_hops, self.min_confidence = max_hops, min_confidence
        self.path_limit = path_limit

    def retrieve(self, question: str, tenant_id: str) -> GraphContext:
        linked, unlinked = self.linker.link(question, tenant_id)
        context = GraphContext(
            seed_entities=[e.name for e in linked], unlinked_entities=unlinked
        )
        if not linked:
            # No anchor means no traversal: the caller falls back to vector search.
            logger.info("graph.no_entities_linked", extra={"question": question[:80]})
            return context
        seen: set[str] = set()
        for entity in linked:
            for path in self.store.paths_from(
                tenant_id,
                entity.canonical_name,
                max_hops=self.max_hops,
                min_confidence=self.min_confidence,
                limit=self.path_limit,
            ):
                fresh = [t for t in path_triples(path) if t not in seen]
                seen.update(fresh)
                context.triples += fresh
                context.evidence += path.evidence
                context.source_uris += path.sources
                context.path_count += 1
        return context


# endregion
