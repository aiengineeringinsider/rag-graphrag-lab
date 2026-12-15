"""Graph access behind a protocol, with a Neo4j implementation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from raglab.core.optional import optional_import, require

neo4j = optional_import("neo4j")

HUB_DEGREE_THRESHOLD = 500
QUERY_TIMEOUT_S = 5.0


@dataclass(frozen=True, slots=True)
class GraphPath:
    """One traversal result: node names, relationship types, and provenance."""

    names: list[str]
    types: list[str]
    evidence: list[str]
    sources: list[str]
    confidence: float
    hops: int


class GraphStore(Protocol):
    def paths_from(
        self,
        tenant_id: str,
        canonical: str,
        *,
        max_hops: int,
        min_confidence: float,
        limit: int,
    ) -> list[GraphPath]: ...

    def write(self, cypher: str, params: dict[str, Any]) -> None: ...


# region book: ch11-local-cypher
LOCAL_SEARCH_CYPHER = """
MATCH (seed:Entity {tenant_id: $tenant_id, canonical_name: $canonical})
CALL (seed) {
    MATCH path = (seed)-[rels:RELATES*1..%(max_hops)d]-(reached:Entity)
    WHERE all(r IN rels WHERE r.confidence >= $min_confidence)
      // Skip hubs at every hop: the bound that prevents explosion, because it
      // applies during expansion rather than after it.
      AND all(n IN nodes(path) WHERE n = seed OR count { (n)--() } < $hub_threshold)
      AND reached.tenant_id = $tenant_id
    RETURN path
    LIMIT $path_limit
}
RETURN [n IN nodes(path) | n.name]               AS names,
       [r IN relationships(path) | r.rel_type]   AS types,
       [r IN relationships(path) | r.evidence]   AS evidence,
       [r IN relationships(path) | r.source_uri] AS sources,
       reduce(s = 1.0, r IN relationships(path) | s * r.confidence) AS confidence,
       length(path)                              AS hops
ORDER BY confidence DESC, hops ASC
"""
# endregion


class Neo4jGraphStore:
    """``GraphStore`` over the official Neo4j driver, one session per call."""

    def __init__(self, driver: Any, *, database: str | None = None) -> None:
        self._driver = driver
        self._database = database

    @classmethod
    def connect(cls, uri: str, user: str, password: str) -> Neo4jGraphStore:
        lib = require(neo4j, "neo4j", "graph")
        return cls(lib.GraphDatabase.driver(uri, auth=(user, password)))

    def paths_from(
        self,
        tenant_id: str,
        canonical: str,
        *,
        max_hops: int,
        min_confidence: float,
        limit: int,
    ) -> list[GraphPath]:
        # max_hops is an int we control; Cypher cannot parameterise path lengths.
        cypher = LOCAL_SEARCH_CYPHER % {"max_hops": int(max_hops)}
        records, _, _ = self._driver.execute_query(
            cypher,
            tenant_id=tenant_id,
            canonical=canonical,
            min_confidence=min_confidence,
            hub_threshold=HUB_DEGREE_THRESHOLD,
            path_limit=limit,
            database_=self._database,
            routing_="r",
        )
        return [
            GraphPath(
                list(r["names"]),
                list(r["types"]),
                [e for e in r["evidence"] if e],
                [s for s in r["sources"] if s],
                float(r["confidence"]),
                int(r["hops"]),
            )
            for r in records
        ]

    def write(self, cypher: str, params: dict[str, Any]) -> None:
        self._driver.execute_query(cypher, params, database_=self._database)

    def close(self) -> None:
        self._driver.close()


def path_triples(path: GraphPath) -> Sequence[str]:
    return [
        f"{path.names[i]} -[{rel}]-> {path.names[i + 1]}"
        for i, rel in enumerate(path.types)
    ]
