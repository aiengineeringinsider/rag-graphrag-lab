"""Hierarchical community reports.

Reports are written bottom up. A leaf community is described from its own entities
and edges. A parent whose raw context is too big for the budget swaps its largest
sub-communities for their already written reports, which is how GraphRAG keeps every
report inside one prompt.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from raglab.core.protocols import PromptFn
from raglab.core.tokens import CHARS_PER_TOKEN, estimate_tokens
from raglab.graphrag.communities import Community
from raglab.graphrag.graph_build import KnowledgeGraph
from raglab.structured.parsing import loads_object

MAX_RATING = 10.0
DEFAULT_BUDGET = 8000


@dataclass
class CommunityReport:
    community_id: int
    level: int
    title: str
    summary: str
    rating: float
    rating_explanation: str = ""
    findings: list[dict[str, str]] = field(default_factory=list)

    def as_text(self) -> str:
        lines = [f"# {self.title}", self.summary]
        lines += [
            f"- {f.get('summary', '')}: {f.get('explanation', '')}" for f in self.findings
        ]
        return "\n".join(lines)


def _entity_lines(graph: KnowledgeGraph, nodes: Sequence[str]) -> list[tuple[int, str]]:
    rows = []
    for name in nodes:
        entity = graph.entities[name]
        text = " ".join(entity.descriptions)
        rows.append((graph.degree(name), f"{name} ({entity.type}): {text}"))
    return rows


def _edge_lines(graph: KnowledgeGraph, nodes: Sequence[str]) -> list[tuple[int, str]]:
    inside = set(nodes)
    rows = []
    for (a, b), edge in graph.edges.items():
        if a in inside and b in inside:
            rank = graph.degree(a) + graph.degree(b)
            rows.append((rank, f"{a} -- {b}: {'; '.join(edge.descriptions)}"))
    return rows


def raw_context(graph: KnowledgeGraph, nodes: Sequence[str]) -> str:
    """Entities and internal edges, most connected first."""
    rows = sorted(_entity_lines(graph, nodes) + _edge_lines(graph, nodes), reverse=True)
    return "\n".join(text for _, text in rows)


def _truncate(text: str, max_tokens: int) -> str:
    if estimate_tokens(text) <= max_tokens:
        return text
    return text[: int(max_tokens * CHARS_PER_TOKEN)]


# region book: ch21-community-context
def community_context(
    community: Community[str],
    graph: KnowledgeGraph,
    communities: Mapping[int, Community[str]],
    reports: Mapping[int, CommunityReport],
    max_tokens: int = DEFAULT_BUDGET,
) -> str:
    """Raw context if it fits; otherwise substitute child reports, largest first."""
    text = raw_context(graph, community.nodes)
    if estimate_tokens(text) <= max_tokens or not community.children:
        return _truncate(text, max_tokens)
    children = sorted(
        community.children, key=lambda c: len(communities[c].nodes), reverse=True
    )
    replaced: set[str] = set()
    parts: list[str] = []
    for child_id in children:
        if child_id not in reports:
            continue
        parts.append(reports[child_id].as_text())
        replaced |= set(communities[child_id].nodes)
        rest = [n for n in community.nodes if n not in replaced]
        candidate = "\n\n".join([*parts, raw_context(graph, rest)])
        if estimate_tokens(candidate) <= max_tokens:
            return candidate
    return _truncate("\n\n".join(parts), max_tokens)


# endregion

REPORT_PROMPT = (
    "You are writing a report on one community of a knowledge graph. Return JSON "
    'with keys "title", "summary", "rating" (0 to 10, how important this community '
    'is), "rating_explanation" and "findings" (a list of objects with "summary" and '
    '"explanation"). Use only the data below and do not invent facts.\n'
)


def _rating(raw: object) -> float:
    try:
        return min(max(float(raw), 0.0), MAX_RATING)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def parse_report(reply: str, community: Community[str]) -> CommunityReport:
    """Tolerate code fences and stray prose; clamp the rating to 0..10."""
    data = loads_object(reply)
    findings = [
        {str(k): str(v) for k, v in f.items()}
        for f in data.get("findings", [])
        if isinstance(f, dict)
    ]
    return CommunityReport(
        community.id,
        community.level,
        str(data.get("title") or f"Community {community.id}"),
        str(data.get("summary", "")),
        _rating(data.get("rating", 0)),
        str(data.get("rating_explanation", "")),
        findings,
    )


# region book: ch21-generate-reports
def generate_reports(
    communities: Sequence[Community[str]],
    graph: KnowledgeGraph,
    llm: PromptFn,
    max_tokens: int = DEFAULT_BUDGET,
) -> dict[int, CommunityReport]:
    """Deepest level first, so every parent can lean on its children's reports."""
    by_id = {c.id: c for c in communities}
    reports: dict[int, CommunityReport] = {}
    for community in sorted(communities, key=lambda c: (-c.level, c.id)):
        context = community_context(community, graph, by_id, reports, max_tokens)
        reports[community.id] = parse_report(llm(REPORT_PROMPT + context), community)
    return reports


def report_source_chunks(community: Community[str], graph: KnowledgeGraph) -> set[str]:
    """Every chunk behind a report. Needed for citations and for access control."""
    chunks: set[str] = set()
    inside = set(community.nodes)
    for name in community.nodes:
        chunks |= graph.entities[name].source_ids
    for (a, b), edge in graph.edges.items():
        if a in inside and b in inside:
            chunks |= edge.source_ids
    return chunks


# endregion
