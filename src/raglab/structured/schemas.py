"""Pydantic output schemas, strict export, citation checks and upgraders (Chapter 14)."""

from __future__ import annotations

import copy
import json as _json
from datetime import date
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


# region book: ch14-converting-pydantic-schema-strict
def to_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively forbid extra keys, require every property, and drop defaults."""
    s = copy.deepcopy(schema)

    def visit(node: object) -> None:
        if isinstance(node, dict):
            node.pop("default", None)
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"].keys())
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(s)
    return s


# endregion


# region book: ch14-grounded-answer-claims-structured
class Confidence(StrEnum):
    high = "high"
    medium = "medium"
    low = "low"


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str = Field(
        pattern=r"^S\d+$", description="Id of a provided source, e.g. S2"
    )
    quote: str = Field(
        min_length=1,
        max_length=400,
        description="Verbatim sentence from that source supporting the claim",
    )


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="One factual statement from the answer")
    citations: list[Citation] = Field(min_length=1)


class RAGAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["2"] = "2"
    answer: str = Field(description="Answer for the user, at most 150 words")
    claims: list[Claim] = Field(default_factory=list)
    confidence: Confidence
    abstained: bool = False
    follow_up_questions: list[str] = Field(default_factory=list, max_length=3)


# endregion


# region book: ch14-exporting-named-strict-schema
def export_schema(model: type[BaseModel], strict: bool = True) -> dict[str, Any]:
    """JSON Schema for a model, optionally converted to the strict subset."""
    schema = model.model_json_schema()
    return to_strict_schema(schema) if strict else schema


def schema_name(model: type[BaseModel]) -> str:
    """Stable provider-facing name, including the schema version if the model has one."""
    version = model.model_fields.get("schema_version")
    suffix = f"_v{version.default}" if version is not None and version.default else ""
    return f"{model.__name__}{suffix}"


# endregion


# region book: ch14-coercion-where-harmless-strictness
class LeaveDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    days_requested: int = Field(ge=0, le=60)  # "5" is coerced to 5
    approved: bool = Field(strict=True)  # "yes" is rejected
    start: date  # "2025-07-01" becomes a date
    end: date

    @model_validator(mode="after")
    def end_after_start(self) -> LeaveDecision:
        if self.end < self.start:
            raise ValueError("end must not be before start")
        return self


# endregion


# region book: ch14-nullable-fields-instead-invented
class ContactExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    email: str | None = Field(description="Email as written in the text, or null if absent")
    phone: str | None = Field(
        description="Phone as written, or null if absent; never guess"
    )
    company: str | None


# endregion


# region book: ch14-nested-invoice-consistency-rule
class Address(BaseModel):
    model_config = ConfigDict(extra="forbid")
    street: str
    city: str
    country: str = Field(pattern=r"^[A-Z]{2}$", description="ISO 3166-1 alpha-2 code")


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str
    quantity: float = Field(gt=0)
    unit_price: float = Field(ge=0)


class Invoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    invoice_number: str
    supplier: Address
    items: list[LineItem] = Field(min_length=1)
    total: float = Field(ge=0)

    @model_validator(mode="after")
    def total_matches_items(self) -> Invoice:
        computed = round(sum(i.quantity * i.unit_price for i in self.items), 2)
        if abs(computed - self.total) > 0.01:
            raise ValueError(f"total {self.total} does not match items sum {computed}")
        return self


# endregion


# region book: ch14-bounded-arrays-enumerations-escape
Category = Literal["billing", "access", "bug", "how_to", "other"]


class TicketTriage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: Category
    priority: Literal["low", "medium", "high", "urgent"]
    products: list[str] = Field(default_factory=list, max_length=5)
    needs_human: bool


# endregion


# region book: ch14-verifying-structured-citations-against
def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def check_citations(answer: RAGAnswer, id_map: dict[str, str]) -> list[str]:
    """Return problems: unknown source ids and quotes not found in their source."""
    problems = []
    for i, claim in enumerate(answer.claims):
        for c in claim.citations:
            if c.source_id not in id_map:
                problems.append(f"claims.{i}: unknown source {c.source_id}")
            elif _norm(c.quote) not in _norm(id_map[c.source_id]):
                problems.append(f"claims.{i}: quote not found in {c.source_id}")
    return problems


# endregion


# region book: ch14-reading-any-stored-version
def _v1_to_v2(record: dict[str, Any]) -> dict[str, Any]:
    """v1 had a flat 'sources' list of ids; v2 has claims with structured citations."""
    record = dict(record)
    sources = record.pop("sources", [])
    record["claims"] = (
        [
            {
                "text": record.get("answer", ""),
                "citations": [{"source_id": s, "quote": "(migrated)"} for s in sources],
            }
        ]
        if sources
        else []
    )
    record.setdefault("confidence", "medium")
    record["schema_version"] = "2"
    return record


UPGRADERS = {"1": _v1_to_v2}


def load_answer(raw: str) -> RAGAnswer:
    record = _json.loads(raw)
    version = str(record.get("schema_version", "1"))
    while version in UPGRADERS:
        record = UPGRADERS[version](record)
        version = str(record["schema_version"])
    return RAGAnswer.model_validate(record)


# endregion
