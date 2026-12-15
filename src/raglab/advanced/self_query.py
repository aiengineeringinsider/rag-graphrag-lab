"""Self-query: let the model propose filters, then validate every one of them."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from raglab.core.protocols import PromptFn

Op = Literal["eq", "gte", "lte", "in"]
ALLOWED_OPS: frozenset[str] = frozenset({"eq", "gte", "lte", "in"})
ALLOWED_FIELDS: dict[str, type] = {
    "team": str,
    "doc_type": str,
    "year": int,
    "product": str,
}

PROMPT = """Split the question into a search query and metadata filters.
Filterable fields: {fields}. Operators: eq, gte, lte, in.
Reply with JSON: {{"query": str, "filters": [{{"field", "op", "value"}}]}}
Question: {question}"""


@dataclass(frozen=True, slots=True)
class FieldFilter:
    field: str
    op: Op
    value: Any


def _coerce(raw: Mapping[str, Any], allowed: Mapping[str, type]) -> FieldFilter | None:
    """A filter survives only if its field, operator, and value type are all valid."""
    field, op, value = str(raw.get("field")), str(raw.get("op")), raw.get("value")
    if field not in allowed or op not in ALLOWED_OPS:
        return None
    cast = allowed[field]
    try:
        if op == "in":
            if not isinstance(value, list):
                return None
            return FieldFilter(field, "in", [cast(v) for v in value])
        return FieldFilter(field, op, cast(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


# region book: ch11-self-query
def self_query(
    question: str, llm: PromptFn, allowed: Mapping[str, type] = ALLOWED_FIELDS
) -> tuple[str, list[FieldFilter]]:
    """Return (search_text, validated_filters). Invalid parts are dropped, not trusted."""
    fields = ", ".join(f"{name} ({typ.__name__})" for name, typ in allowed.items())
    try:
        data = json.loads(llm(PROMPT.format(fields=fields, question=question)))
    except json.JSONDecodeError:
        return question, []
    if not isinstance(data, dict):
        return question, []
    filters = [
        f
        for raw in data.get("filters") or []
        if isinstance(raw, dict)
        if (f := _coerce(raw, allowed)) is not None
    ]
    text = data.get("query")
    return (text if isinstance(text, str) and text.strip() else question), filters


# endregion
