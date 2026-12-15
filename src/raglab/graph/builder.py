"""Knowledge-graph construction: schema-constrained extraction and idempotent writes."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from raglab.core.protocols import PromptFn
from raglab.graph.store import GraphStore

logger = logging.getLogger(__name__)

NODE_LABELS = frozenset(
    {
        "Person",
        "Organization",
        "Product",
        "Technology",
        "Location",
        "Project",
        "Concept",
        "Event",
    }
)
RELATIONSHIP_TYPES = frozenset(
    {
        "WORKS_AT",
        "FOUNDED",
        "ACQUIRED",
        "PARTNERS_WITH",
        "SUPPLIES",
        "COMPETES_WITH",
        "LOCATED_IN",
        "USES",
        "PART_OF",
        "MENTIONS",
        "REPORTS_TO",
        "SUBCONTRACTS_ON",
        "SUPERSEDES",
    }
)
# Generic terms that would become hub nodes and turn traversals into outages.
STOP_ENTITIES = frozenset(
    {
        "data",
        "system",
        "systems",
        "user",
        "users",
        "customer",
        "customers",
        "company",
        "team",
        "product",
        "service",
        "process",
        "information",
        "technology",
    }
)
MAX_INPUT_CHARS = 4000
MAX_EVIDENCE_CHARS = 400
JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
LEGAL_SUFFIXES = re.compile(
    r"\b(inc|llc|ltd|limited|corp|corporation|gmbh|plc|co)\b\.?", re.IGNORECASE
)

EXTRACT_PROMPT = """Extract entities and relationships from the text.
Allowed entity types: {labels}
Allowed relationship types: {types}
Rules: use only allowed types; names exactly as written; source and target must be
listed entities; confidence 0 to 1; evidence is the shortest verbatim quote.
Output one JSON object:
{{"entities": [{{"name": "", "type": "", "confidence": 0.0}}],
  "relationships": [{{"source": "", "target": "", "type": "", "confidence": 0.0,
                      "evidence": ""}}]}}
TEXT
{text}
JSON"""

NODE_CYPHER = """
MERGE (e:Entity {tenant_id: $tenant_id, canonical_name: $canonical})
ON CREATE SET e.name = $name, e.created_at = datetime()
SET e.entity_type = $label,
    e.confidence = CASE WHEN coalesce(e.confidence, 0) < $confidence
                        THEN $confidence ELSE e.confidence END
"""
# One :RELATES type with the semantic type as a property keeps MERGE fully
# parameterised: interpolating a model-chosen type into Cypher is an injection risk.
REL_CYPHER = """
MATCH (a:Entity {tenant_id: $tenant_id, canonical_name: $source})
MATCH (b:Entity {tenant_id: $tenant_id, canonical_name: $target})
MERGE (a)-[r:RELATES {rel_type: $rel_type, source_uri: $source_uri}]->(b)
SET r.confidence = $confidence, r.evidence = $evidence, r.chunk_id = $chunk_id
"""


@dataclass(frozen=True, slots=True)
class Entity:
    name: str
    label: str
    confidence: float


@dataclass(frozen=True, slots=True)
class Relationship:
    source: str
    target: str
    rel_type: str
    confidence: float
    evidence: str


@dataclass
class Extraction:
    entities: list[Entity] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    parse_failed: bool = False


def _confidence(raw: Mapping[str, Any]) -> float:
    try:
        return float(raw.get("confidence", 1.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _entities(items: Sequence[Any], min_conf: float, out: Extraction) -> set[str]:
    names: set[str] = set()
    for raw in (i for i in items if isinstance(i, dict)):
        name, label = str(raw.get("name", "")).strip(), str(raw.get("type", "")).strip()
        conf = _confidence(raw)
        if not name or label not in NODE_LABELS or name.lower() in STOP_ENTITIES:
            out.rejected.append(f"entity:{name}:{label}")
        elif conf < min_conf:
            out.rejected.append(f"low_confidence:{name}")
        else:
            out.entities.append(Entity(name, label, conf))
            names.add(name)
    return names


# region book: ch11-extract
def extract_graph(text: str, llm: PromptFn, min_confidence: float = 0.5) -> Extraction:
    """Extract a schema-valid subgraph from one chunk; reject what does not fit."""
    prompt = EXTRACT_PROMPT.format(
        labels=", ".join(sorted(NODE_LABELS)),
        types=", ".join(sorted(RELATIONSHIP_TYPES)),
        text=text[:MAX_INPUT_CHARS],
    )
    match = JSON_OBJECT.search(llm(prompt))
    try:
        payload = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        payload = None
    if not isinstance(payload, dict):
        return Extraction(parse_failed=True)
    out = Extraction()
    names = _entities(payload.get("entities", []), min_confidence, out)
    for raw in (r for r in payload.get("relationships", []) if isinstance(r, dict)):
        src, dst = str(raw.get("source", "")).strip(), str(raw.get("target", "")).strip()
        rel = str(raw.get("type", "")).strip().upper().replace(" ", "_")
        if src not in names or dst not in names:  # dangling edges create phantom nodes
            out.rejected.append(f"dangling:{src}->{dst}")
        elif rel not in RELATIONSHIP_TYPES or _confidence(raw) < min_confidence:
            out.rejected.append(f"relationship:{rel}")
        else:
            evidence = str(raw.get("evidence", ""))[:MAX_EVIDENCE_CHARS]
            out.relationships.append(
                Relationship(src, dst, rel, _confidence(raw), evidence)
            )
    return out


# endregion


def canonicalize(name: str) -> str:
    """Deterministic canonical key; tuned for precision, because a bad merge is worse."""
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    folded = LEGAL_SUFFIXES.sub("", folded.lower())
    folded = re.sub(r"[^a-z0-9\s]", " ", folded)
    return re.sub(r"\s+", " ", folded).strip()


def write_subgraph(
    store: GraphStore,
    extraction: Extraction,
    *,
    tenant_id: str,
    source_uri: str,
    chunk_id: str,
    aliases: Mapping[str, str] | None = None,
) -> int:
    """MERGE entities and relationships with provenance; safe to re-run."""
    alias = {canonicalize(k): canonicalize(v) for k, v in (aliases or {}).items()}

    def key(name: str) -> str:
        return alias.get(canonicalize(name), canonicalize(name))

    for e in extraction.entities:
        store.write(
            NODE_CYPHER,
            {
                "tenant_id": tenant_id,
                "canonical": key(e.name),
                "name": e.name,
                "label": e.label,
                "confidence": e.confidence,
            },
        )
    for r in extraction.relationships:
        store.write(
            REL_CYPHER,
            {
                "tenant_id": tenant_id,
                "source": key(r.source),
                "target": key(r.target),
                "rel_type": r.rel_type,
                "confidence": r.confidence,
                "evidence": r.evidence,
                "source_uri": source_uri,
                "chunk_id": chunk_id,
            },
        )
    return len(extraction.entities) + len(extraction.relationships)


def triples_to_sentences(triples: Sequence[tuple[str, str, str]]) -> list[str]:
    """Render graph facts as sentences so they rerank and read like text."""
    return [f"{s} {p.lower().replace('_', ' ')} {o}." for s, p, o in triples]
