"""Entity resolution.

Extraction names the same thing many ways ("Halden Logistics", "HALDEN LOGISTICS
LTD", "Halden"). Resolution merges them before the graph is built, because every
duplicate splits an entity's edges and so splits its community.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from raglab.embeddings.similarity import cosine_similarity
from raglab.graphrag.extraction import Entity, Relation

LEGAL_SUFFIXES = frozenset(
    {
        "INC",
        "LTD",
        "LLC",
        "PLC",
        "GMBH",
        "CORP",
        "CORPORATION",
        "CO",
        "COMPANY",
        "LIMITED",
        "SA",
        "AG",
        "BV",
        "NV",
    }
)
EmbedFn = Callable[[str], list[float]]


# region book: ch21-normalize-name
def normalize_name(name: str) -> str:
    """Uppercase, drop punctuation and trailing legal suffixes."""
    words = re.sub(r"[^A-Z0-9 ]+", " ", name.upper()).split()
    while len(words) > 1 and words[-1] in LEGAL_SUFFIXES:
        words.pop()
    return " ".join(words)


# endregion


def name_similarity(a: str, b: str) -> float:
    """Character similarity of the normalized names, from 0 to 1."""
    a, b = normalize_name(a), normalize_name(b)
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


class UnionFind:
    """Disjoint sets over names; the smaller name becomes the root."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # path halving
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


@dataclass
class ResolutionResult:
    mapping: dict[str, str]  # every name -> canonical name
    review_pairs: list[tuple[str, str, float]] = field(default_factory=list)


# region book: ch21-resolve-entities
def resolve_entities(
    entities: dict[str, Entity],
    *,
    accept: float = 0.92,
    review: float = 0.80,
    embed: EmbedFn | None = None,
    embed_accept: float = 0.85,
) -> ResolutionResult:
    """Block by type, merge clear matches, and queue the uncertain band for review.

    Pairs at or above ``accept`` merge. Pairs in ``[review, accept)`` merge only when
    an embedding of the descriptions agrees; with no embed function they go to a human.
    """
    blocks: dict[str, list[str]] = {}
    for name, entity in entities.items():
        blocks.setdefault(entity.type, []).append(name)
    uf = UnionFind()
    pending: list[tuple[str, str, float]] = []
    for names in blocks.values():  # never compare a PERSON to a GEO
        names.sort()
        for i, a in enumerate(names):
            uf.find(a)
            for b in names[i + 1 :]:
                score = name_similarity(a, b)
                if score >= accept:
                    uf.union(a, b)
                elif score >= review:
                    if embed is None:
                        pending.append((a, b, round(score, 3)))
                        continue
                    da = " ".join(entities[a].descriptions)
                    db = " ".join(entities[b].descriptions)
                    if cosine_similarity(embed(da), embed(db)) >= embed_accept:
                        uf.union(a, b)
    groups: dict[str, list[str]] = {}
    for name in entities:
        groups.setdefault(uf.find(name), []).append(name)
    mapping = {}
    for members in groups.values():  # canonical: the most mentioned name
        canon = max(members, key=lambda n: (len(entities[n].source_ids), -len(n), n))
        for name in members:
            mapping[name] = canon
    return ResolutionResult(mapping, pending)


# endregion


def apply_resolution(
    entities: dict[str, Entity], relations: list[Relation], mapping: dict[str, str]
) -> tuple[dict[str, Entity], list[Relation]]:
    """Rewrite names to canonical ones, merging descriptions and provenance."""
    merged: dict[str, Entity] = {}
    for name, entity in entities.items():
        canon = mapping.get(name, name)
        target = merged.setdefault(canon, Entity(canon, entity.type))
        target.descriptions.extend(entity.descriptions)
        target.source_ids |= entity.source_ids
    rewritten = []
    for rel in relations:
        src, tgt = mapping.get(rel.source, rel.source), mapping.get(rel.target, rel.target)
        if src != tgt:  # a merge can turn an edge into a loop
            rewritten.append(
                Relation(src, tgt, rel.description, rel.weight, set(rel.source_ids))
            )
    return merged, rewritten
