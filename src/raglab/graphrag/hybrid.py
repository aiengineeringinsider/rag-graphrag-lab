"""Routing and hybrid vector plus graph retrieval.

Most questions do not need the graph. A router sends single-fact questions to the
vector index, entity-centred and multi-hop questions to local search, whole-corpus
questions to global search, and exact counts to a guarded Cypher query. When both a
vector and a graph ranking exist, reciprocal rank fusion merges them without tuning
score scales.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from enum import StrEnum

from raglab.retrieval.fusion import rrf_fuse

GLOBAL_CUES = (
    "main themes",
    "overall",
    "across all",
    "summarize the",
    "summarise the",
    "what are the top",
    "trends",
    "in general",
    "big picture",
)
MULTI_HOP_CUES = (
    "connected to",
    "relationship between",
    "linked to",
    "who else",
    "how is",
    "path from",
    "depends on",
    "related to",
)
AGGREGATE_CUES = ("how many", "count of", "total number", "list all")
SearchFn = Callable[[str, int], list[str]]


class Route(StrEnum):
    VECTOR = "vector"
    LOCAL = "local"
    GLOBAL = "global"
    CYPHER = "cypher"


# region book: ch22-route-fuse
def heuristic_route(question: str, known_entities: Iterable[str]) -> Route:
    """A cheap first router. Log its misses and replace it with a classifier later."""
    q = question.lower()
    if any(cue in q for cue in AGGREGATE_CUES):
        return Route.CYPHER  # exact counts need a query, not text
    if any(cue in q for cue in GLOBAL_CUES):
        return Route.GLOBAL
    named = [e for e in known_entities if e.lower() in q]
    if len(named) >= 2 or (named and any(cue in q for cue in MULTI_HOP_CUES)):
        return Route.LOCAL
    return Route.VECTOR


def hybrid_graph_vector(
    question: str, vector_search: SearchFn, graph_search: SearchFn, top_k: int = 8
) -> list[str]:
    """Fuse chunk ids from the vector index and from graph neighbourhood expansion."""
    vec = vector_search(question, top_k * 2)
    graph = graph_search(question, top_k * 2)
    return rrf_fuse([vec, graph])[:top_k]


# endregion


class UnsafeCypherError(ValueError):
    """Generated Cypher that writes, chains statements, or is unbounded."""


# region book: ch22-cypher-guard
WRITE_CLAUSES = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|FOREACH)\b"
    r"|\bCALL\s+(?!db\.index\.)",
    re.IGNORECASE,
)
STRING_LITERAL = re.compile(r"'[^']*'|\"[^\"]*\"")
TRAILING_LIMIT = re.compile(r"\bLIMIT\s+(\d+)\s*;?\s*$", re.IGNORECASE)


def guard_generated_cypher(query: str, max_limit: int = 100) -> str:
    """Reject writes and procedure calls; demand a LIMIT and cap it.

    Run generated Cypher as a read-only database user as well. A regex is a second
    fence, not the only one.
    """
    stripped = STRING_LITERAL.sub("''", query)  # ignore string literals
    if WRITE_CLAUSES.search(stripped):
        raise UnsafeCypherError("generated Cypher may only read")
    if ";" in stripped.strip().rstrip(";"):
        raise UnsafeCypherError("one statement only")
    match = TRAILING_LIMIT.search(stripped)
    if not match:
        raise UnsafeCypherError("generated Cypher must end with LIMIT n")
    if int(match.group(1)) > max_limit:
        query = query[: query.upper().rfind("LIMIT")] + f"LIMIT {max_limit}"
    return query.strip().rstrip(";")


# endregion
