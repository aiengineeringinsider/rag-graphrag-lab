"""Validated tool plans and self-ask multi-hop reasoning (Chapter 15)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

# region book: ch15-validating-executing-tool-plan
REF = re.compile(r"\{step(\d+)\}")


def parse_plan(raw: str, tools: set[str], max_steps: int = 5) -> list[dict[str, Any]]:
    """Plan JSON: [{"tool": name, "input": text with optional {stepN} references}, ...]."""
    steps = json.loads(raw)
    if not isinstance(steps, list) or not 1 <= len(steps) <= max_steps:
        raise ValueError("plan must be a list of 1 to max_steps steps")
    for i, step in enumerate(steps, start=1):
        if step.get("tool") not in tools:
            raise ValueError(f"step {i}: unknown tool {step.get('tool')}")
        refs = [int(n) for n in REF.findall(str(step.get("input", "")))]
        if any(n >= i for n in refs):
            raise ValueError(f"step {i}: refers to a later or same step")
    return steps


def execute_plan(
    steps: list[dict[str, Any]], tools: dict[str, Callable[[str], str]]
) -> list[str]:
    results: list[str] = []
    for step in steps:
        text = REF.sub(lambda m: results[int(m.group(1)) - 1], str(step["input"]))
        results.append(tools[step["tool"]](text))
    return results


# endregion


# region book: ch15-self-ask-multi-hop
def multi_hop_answer(
    question: str,
    llm: Callable[[str], str],
    answer_from_sources: Callable[[str], str],
    max_hops: int = 3,
) -> dict[str, Any]:
    """Ask sub-questions one at a time; stop when the model says FINAL or a hop fails."""
    hops: list[dict[str, Any]] = []
    for _ in range(max_hops):
        known = "\n".join(f"Q: {h['q']}\nA: {h['a']}" for h in hops) or "(nothing yet)"
        step = llm(
            f"Question: {question}\nKnown so far:\n{known}\n"
            "Reply 'NEXT: <sub-question>' or 'FINAL: <answer>'."
        ).strip()
        if step.upper().startswith("FINAL:"):
            return {"answer": step[6:].strip(), "hops": hops, "stop": "final"}
        if not step.upper().startswith("NEXT:"):
            return {"answer": None, "hops": hops, "stop": "unparseable"}
        sub = step[5:].strip()
        answer = answer_from_sources(sub)
        if answer.startswith("INSUFFICIENT_EVIDENCE"):
            return {
                "answer": None,
                "hops": [*hops, {"q": sub, "a": answer}],
                "stop": "hop_unanswerable",
            }
        hops.append({"q": sub, "a": answer})
    return {"answer": None, "hops": hops, "stop": "max_hops"}


# endregion
