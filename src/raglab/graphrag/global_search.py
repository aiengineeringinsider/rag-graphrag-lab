"""GraphRAG global search over community reports.

Map: shuffled batches of reports each yield scored key points. Reduce: the best
points, highest score first, are packed into one budget and synthesised. Dynamic
selection walks the hierarchy from the root and skips subtrees a cheap rating call
marks irrelevant.
"""

from __future__ import annotations

import random
import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from raglab.core.protocols import PromptFn
from raglab.core.tokens import estimate_tokens
from raglab.graphrag.communities import Community
from raglab.graphrag.reports import CommunityReport
from raglab.structured.parsing import loads_object

MAP_PROMPT = (
    "Using only the reports below, list the key points that help answer the question. "
    'Return JSON {"points": [{"description": str, "score": int}]} where score is 0 to '
    "100 for how much the point helps. Return an empty list if nothing helps.\n"
)
NO_ANSWER = "The indexed data does not answer this question."
ScoredPoint = tuple[int, str]


@dataclass(frozen=True)
class GlobalResult:
    answer: str
    points: list[ScoredPoint]
    map_calls: int


def _points(reply: str) -> list[ScoredPoint]:
    points = []
    for point in loads_object(reply).get("points", []):
        if not isinstance(point, dict):
            continue
        try:
            score = int(point.get("score", 0))
        except (TypeError, ValueError):
            continue
        text = str(point.get("description", "")).strip()
        if score > 0 and text:  # zero-score points are dropped
            points.append((score, text))
    return points


# region book: ch22-map-reduce
def batch_reports(
    reports: Sequence[CommunityReport], max_tokens: int, seed: int = 0
) -> list[list[CommunityReport]]:
    """Shuffle, then pack. Shuffling stops one batch holding every related report."""
    shuffled = list(reports)
    random.Random(seed).shuffle(shuffled)
    batches: list[list[CommunityReport]] = [[]]
    used = 0
    for report in shuffled:
        cost = estimate_tokens(report.as_text())
        if batches[-1] and used + cost > max_tokens:
            batches.append([])
            used = 0
        batches[-1].append(report)
        used += cost
    return [b for b in batches if b]


def map_reduce_global(
    question: str,
    reports: Sequence[CommunityReport],
    llm: PromptFn,
    *,
    map_tokens: int = 12000,
    reduce_tokens: int = 12000,
    seed: int = 0,
) -> GlobalResult:
    batches = batch_reports(reports, map_tokens, seed)
    points: list[ScoredPoint] = []
    for batch in batches:
        body = "\n\n".join(r.as_text() for r in batch)
        points += _points(llm(MAP_PROMPT + body + f"\n\nQuestion: {question}"))
    points.sort(key=lambda p: -p[0])
    if not points:
        return GlobalResult(NO_ANSWER, [], len(batches))
    kept, used = [], 0
    for score, text in points:
        if used + estimate_tokens(text) > reduce_tokens:
            break
        kept.append((score, text))
        used += estimate_tokens(text)
    listing = "\n".join(f"- ({score}) {text}" for score, text in kept)
    answer = llm(
        "Combine these scored key points into one answer to the question. Prefer "
        "higher scores, remove repetition, and keep the structure the question asks "
        f"for.\n{listing}\n\nQuestion: {question}"
    )
    return GlobalResult(answer, kept, len(batches))


# endregion


# region book: ch22-dynamic-select
def dynamic_select(
    question: str,
    communities: Sequence[Community[str]],
    reports: Mapping[int, CommunityReport],
    llm: PromptFn,
    *,
    threshold: int = 1,
    max_level: int = 2,
    keep_parent: bool = False,
) -> tuple[list[int], int]:
    """Rate reports root down; descend only into relevant subtrees.

    Returns the selected community ids and the number of rating calls, which is the
    cost this saves against mapping over every report at a deep level.
    """
    by_id = {c.id: c for c in communities}
    frontier = deque(c.id for c in communities if c.parent is None)
    selected, calls = [], 0
    while frontier:
        cid = frontier.popleft()
        if cid not in reports:
            continue
        reply = llm(
            "Rate from 0 to 5 how relevant this report is to the question. Reply with "
            f"the number only.\n{reports[cid].as_text()}\nQuestion: {question}"
        )
        calls += 1
        match = re.search(r"\d+", reply)
        rating = int(match.group(0)) if match else 0
        if rating < threshold:
            continue  # prune the whole subtree
        community = by_id[cid]
        if community.children and community.level < max_level:
            frontier.extend(community.children)
            if keep_parent:
                selected.append(cid)
        else:
            selected.append(cid)
    return selected, calls


# endregion


# region book: ch22-report-acl
def filter_reports_for_user(
    reports: Mapping[int, CommunityReport],
    report_chunks: Mapping[int, set[str]],
    readable: set[str],
) -> dict[int, CommunityReport]:
    """A report mixes many sources, so the reader must be allowed every one of them."""
    return {
        cid: r
        for cid, r in reports.items()
        if cid in report_chunks and report_chunks[cid] <= readable
    }


# endregion
