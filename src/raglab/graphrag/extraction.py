"""Entity and relation extraction with gleaning.

The record format follows Microsoft GraphRAG: tuples separated by ``##``, fields
separated by ``<|>``, and a completion marker at the end. Any ``PromptFn`` works.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from raglab.core.protocols import PromptFn

TUPLE, RECORD, DONE = "<|>", "##", "<|COMPLETE|>"
DEFAULT_TYPES = ("ORGANIZATION", "PERSON", "GEO", "EVENT")
MIN_STRENGTH, MAX_STRENGTH = 1.0, 10.0
ENTITY_FIELDS, RELATION_FIELDS = 4, 5


@dataclass
class Entity:
    name: str
    type: str
    descriptions: list[str] = field(default_factory=list)
    source_ids: set[str] = field(default_factory=set)


@dataclass
class Relation:
    source: str
    target: str
    description: str
    weight: float
    source_ids: set[str] = field(default_factory=set)


Extraction = tuple[dict[str, Entity], list[Relation]]


def build_extraction_prompt(text: str, entity_types: Sequence[str] = DEFAULT_TYPES) -> str:
    """The schema goes in the prompt; the parser enforces it again afterwards."""
    return (
        "Identify every entity of these types: " + ", ".join(entity_types) + ".\n"
        f'For each entity write ("entity"{TUPLE}NAME{TUPLE}TYPE{TUPLE}DESCRIPTION).\n'
        "For each pair of clearly related entities write "
        f'("relationship"{TUPLE}SOURCE{TUPLE}TARGET{TUPLE}DESCRIPTION{TUPLE}STRENGTH)'
        " with STRENGTH from 1 to 10.\n"
        f"Separate records with {RECORD} and finish with {DONE}.\n"
        f"Text:\n{text}"
    )


# region book: ch21-parse-extraction
def _fields(record: str) -> list[str]:
    record = record.strip().strip("()").strip()
    return [part.strip().strip('"').strip() for part in record.split(TUPLE)]


def _strength(raw: str) -> float:
    try:
        return min(max(float(raw), MIN_STRENGTH), MAX_STRENGTH)
    except ValueError:
        return MIN_STRENGTH


def parse_extraction(
    reply: str, chunk_id: str, entity_types: Sequence[str] = DEFAULT_TYPES
) -> Extraction:
    """Parse records, drop off-schema types, dangling edges and self-loops."""
    allowed = {t.upper() for t in entity_types}
    entities: dict[str, Entity] = {}
    raw_relations: list[list[str]] = []
    for record in reply.replace(DONE, "").split(RECORD):
        parts = _fields(record)
        if len(parts) == ENTITY_FIELDS and parts[0].lower() == "entity":
            name, etype = parts[1].upper(), parts[2].upper()
            if not name or etype not in allowed:
                continue
            entity = entities.setdefault(name, Entity(name, etype))
            entity.descriptions.append(parts[3])
            entity.source_ids.add(chunk_id)
        elif len(parts) == RELATION_FIELDS and parts[0].lower() == "relationship":
            raw_relations.append(parts)
    relations = []
    for _, raw_src, raw_tgt, desc, strength in raw_relations:
        src, tgt = raw_src.upper(), raw_tgt.upper()
        if src == tgt or src not in entities or tgt not in entities:
            continue  # an edge must join two extracted entities
        relations.append(Relation(src, tgt, desc, _strength(strength), {chunk_id}))
    return entities, relations


# endregion

CONTINUE_PROMPT = (
    "Many entities and relationships were missed in the last extraction. "
    "Add them below in the same format."
)
LOOP_PROMPT = (
    "It appears some entities and relationships may still be missing. "
    "Answer Y if some remain to be added, or N if none remain."
)


# region book: ch21-gleaning
def extract_with_gleaning(
    text: str,
    chunk_id: str,
    llm: PromptFn,
    *,
    max_gleanings: int = 1,
    entity_types: Sequence[str] = DEFAULT_TYPES,
) -> tuple[dict[str, Entity], list[Relation], int]:
    """One extraction call, then up to ``max_gleanings`` follow-up passes.

    Returns the entities, the relations and the number of model calls made, so the
    cost model can be checked against what a pilot run actually spent.
    """
    prompt = build_extraction_prompt(text, entity_types)
    replies = [llm(prompt)]
    transcript = prompt + "\n" + replies[0]
    calls = 1
    for glean in range(max_gleanings):
        transcript += "\n" + CONTINUE_PROMPT
        replies.append(llm(transcript))
        transcript += "\n" + replies[-1]
        calls += 1
        if glean == max_gleanings - 1:
            break  # no point asking after the last pass
        answer = llm(transcript + "\n" + LOOP_PROMPT)
        calls += 1
        if not answer.strip().upper().startswith("Y"):
            break
    entities, relations = parse_extraction(RECORD.join(replies), chunk_id, entity_types)
    return entities, relations, calls


# endregion


def merge_extractions(results: Sequence[Extraction]) -> Extraction:
    """Union per-chunk results. Same name and type means the same entity here."""
    entities: dict[str, Entity] = {}
    relations: list[Relation] = []
    for chunk_entities, chunk_relations in results:
        for name, entity in chunk_entities.items():
            merged = entities.setdefault(name, Entity(name, entity.type))
            merged.descriptions.extend(entity.descriptions)
            merged.source_ids |= entity.source_ids
        relations.extend(chunk_relations)
    return entities, relations
