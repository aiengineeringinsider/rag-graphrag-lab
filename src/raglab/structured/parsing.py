"""Lenient JSON extraction, one-call parsing, and validated tool calls (Chapter 14)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

# region book: ch14-extracting-first-json-value
FENCE = "`" * 3


def extract_json(text: str) -> str | None:
    """Return the first balanced JSON object or array, ignoring code fences and prose."""
    text = text.replace(FENCE + "json", "").replace(FENCE, "")
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def loads_lenient(text: str) -> Any:
    """Parse the extracted JSON value, raising ValueError if there is none."""
    raw = extract_json(text)
    if raw is None:
        raise ValueError("no JSON value found")
    return json.loads(raw)


# endregion


def loads_object(text: str) -> dict[str, Any]:
    """The first JSON object in a model reply, or an empty dict if none parses."""
    try:
        value = loads_lenient(text)
    except ValueError:  # json.JSONDecodeError is a ValueError
        return {}
    return value if isinstance(value, dict) else {}


# region book: ch14-validating-authorising-tool-call
def run_tool_call(
    call: dict[str, Any],
    registry: dict[str, tuple[type[BaseModel], Callable[[Any], Any]]],
    allowed: set[str],
) -> dict[str, Any]:
    """Run call = {"name", "arguments"}; return a result or an error for the model."""
    name = call.get("name")
    if name not in registry:
        return {"error": f"unknown tool {name}"}
    if name not in allowed:
        return {"error": f"tool {name} not permitted for this user"}
    schema, fn = registry[name]
    try:
        args = schema.model_validate(call.get("arguments") or {})
    except ValidationError as exc:
        return {"error": "invalid arguments", "details": exc.errors(include_url=False)}
    return {"result": fn(args)}


# endregion


# region book: ch14-one-parse-function-returning
T = TypeVar("T", bound=BaseModel)


@dataclass
class ParseResult(Generic[T]):
    value: T | None = None
    errors: list[str] = field(default_factory=list)
    raw: str = ""

    @property
    def ok(self) -> bool:
        return self.value is not None


def parse_output(raw: str, model: type[T]) -> ParseResult[T]:
    """Extract, parse, and validate; collect readable errors instead of raising."""
    extracted = extract_json(raw)
    if extracted is None:
        return ParseResult(errors=["no JSON object found in the output"], raw=raw)
    try:
        return ParseResult(value=model.model_validate_json(extracted), raw=raw)
    except ValidationError as exc:
        errs = [
            f"{'.'.join(str(p) for p in e['loc']) or 'root'}: {e['msg']}"
            for e in exc.errors(include_url=False)
        ]
        return ParseResult(errors=errs, raw=raw)


def serialize(obj: BaseModel) -> str:
    return obj.model_dump_json(exclude_none=False)


# endregion
