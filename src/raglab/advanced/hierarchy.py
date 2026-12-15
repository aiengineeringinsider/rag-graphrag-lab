"""Hierarchical retrieval: parents, neighbour expansion, two-level search, references."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from raglab.core.protocols import TokenCounter
from raglab.core.tokens import estimate_tokens
from raglab.core.types import Hit

ChildSearch = Callable[[str, int], list[Hit]]


@dataclass(frozen=True, slots=True)
class ParentHit:
    parent_id: str
    text: str
    score: float
    matched_child: str


# region book: ch11-parent
def parent_document_retrieve(
    query: str,
    search_children: ChildSearch,
    parents: Mapping[str, str],
    *,
    k_children: int = 20,
    max_parents: int = 3,
) -> list[ParentHit]:
    """Match small children, return their deduplicated parents ranked by best child."""
    best: dict[str, Hit] = {}
    for hit in search_children(query, k_children):
        pid = str(hit.get("metadata", {})["parent_id"])
        if pid not in best or hit.get("score", 0.0) > best[pid].get("score", 0.0):
            best[pid] = hit
    ranked = sorted(best.items(), key=lambda kv: kv[1].get("score", 0.0), reverse=True)[
        :max_parents
    ]
    return [ParentHit(pid, parents[pid], h.get("score", 0.0), h["id"]) for pid, h in ranked]


# endregion


# region book: ch11-neighbours
def small_to_big(
    position: int,
    sequence: Sequence[str],
    budget_tokens: int,
    count_tokens: TokenCounter = estimate_tokens,
) -> str:
    """Grow outward from the matched chunk, alternating after and before, within budget."""
    lo = hi = position
    used = count_tokens(sequence[position])
    grew = True
    while grew:
        grew = False
        for j in (hi + 1, lo - 1):
            if 0 <= j < len(sequence) and not lo <= j <= hi:
                cost = count_tokens(sequence[j])
                if used + cost <= budget_tokens:
                    used += cost
                    lo, hi = min(lo, j), max(hi, j)
                    grew = True
    return " ".join(sequence[lo : hi + 1])


# endregion


class ScopedSearch(Protocol):
    def __call__(
        self, query: str, k: int, doc_ids: Sequence[str] | None = None
    ) -> list[Hit]: ...


# region book: ch11-two-level
def hierarchical_retrieve(
    query: str,
    search_docs: ChildSearch,
    search_chunks: ScopedSearch,
    *,
    top_docs: int = 3,
    k: int = 8,
    min_doc_score: float = 0.3,
) -> list[Hit]:
    """Pick documents by summary first, then search chunks inside them."""
    docs = search_docs(query, top_docs)
    if not docs or docs[0].get("score", 0.0) < min_doc_score:
        return search_chunks(query, k)  # flat fallback
    return search_chunks(query, k, doc_ids=[d.get("doc_id", d["id"]) for d in docs])


# endregion


REF = re.compile(
    r"\b(?:see|refer to|subject to|as defined in)\s+"
    r"(section|schedule|appendix|clause)\s+([\w.]+)",
    re.IGNORECASE,
)
Resolver = Callable[[Hit, str, str], Hit | None]


# region book: ch11-recursive
def recursive_retrieve(
    query: str,
    retrieve: Callable[[str], list[Hit]],
    resolve: Resolver,
    *,
    max_depth: int = 2,
    max_nodes: int = 12,
) -> list[tuple[Hit, int]]:
    """Breadth-first expansion along references found in retrieved text."""
    seen: set[str] = set()
    out: list[tuple[Hit, int]] = []
    frontier = deque((node, 0) for node in retrieve(query))
    while frontier and len(out) < max_nodes:
        node, depth = frontier.popleft()
        if node["id"] in seen:
            continue
        seen.add(node["id"])
        out.append((node, depth))
        if depth < max_depth:
            for kind, ref in REF.findall(node["text"]):
                if (target := resolve(node, kind.lower(), ref.rstrip("."))) is not None:
                    frontier.append((target, depth + 1))
    return out


# endregion


# region book: ch11-sentence-window
def sentence_window(n_sentences: int, hit_index: int, window: int = 2) -> tuple[int, int]:
    """Return the [start, end) sentence span around a hit."""
    return max(0, hit_index - window), min(n_sentences, hit_index + window + 1)


def merge_windows(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching spans so no sentence is sent twice."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


# endregion
