"""Failure classification, conservative JSON repair, retry with feedback (Chapter 14)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel

from raglab.structured.parsing import ParseResult, extract_json, parse_output


# region book: ch14-classifying-structured-output-failures
def classify_failure(finish_reason: str | None, result: ParseResult[Any] | None) -> str:
    """Return ok, truncated, refused, no_json, or invalid."""
    if result is not None and result.ok:
        return "ok"
    if finish_reason in {"length", "max_tokens"}:
        return "truncated"
    if finish_reason in {"content_filter", "refusal"}:
        return "refused"
    if result is None or any("no JSON" in e for e in result.errors):
        return "no_json"
    return "invalid"


# endregion


# region book: ch14-generator-that-repairs-validates
M = TypeVar("M", bound=BaseModel)


def generate_structured(
    prompt: str, llm: Callable[[str], str], model: type[M], max_attempts: int = 3
) -> tuple[M, int]:
    """Return (object, attempts). Raise ValueError with every error if all attempts fail."""
    history: list[str] = []
    current = prompt
    for attempt in range(1, max_attempts + 1):
        raw = llm(current)
        result = parse_output(raw, model)
        if not result.ok:
            repaired = repair_json(raw)
            if repaired != raw:
                result = parse_output(repaired, model)
        if result.value is not None:
            return result.value, attempt
        history += result.errors
        current = (
            f"{prompt}\n\nYour previous output was invalid:\n{raw[:2000]}\n"
            "Errors:\n- "
            + "\n- ".join(result.errors[:10])
            + "\nReturn corrected JSON only."
        )
    raise ValueError("structured generation failed: " + "; ".join(history[-10:]))


# endregion


# region book: ch14-conservative-repair-common-json
def close_open_json(text: str) -> str:
    """Close an unterminated string and any unbalanced brackets, in order."""
    stack, in_str, esc = [], False, False
    for ch in text:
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
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    return text + ('"' if in_str else "") + "".join(reversed(stack))


def repair_json(text: str) -> str:
    candidate = extract_json(text) or text[text.find("{") :] if "{" in text else text
    candidate = (
        candidate.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    candidate = re.sub(r"\bTrue\b", "true", candidate)
    candidate = re.sub(r"\bFalse\b", "false", candidate)
    candidate = re.sub(r"\bNone\b", "null", candidate)
    candidate = close_open_json(candidate)
    return re.sub(r",\s*([}\]])", r"\1", candidate)  # trailing commas


# endregion
