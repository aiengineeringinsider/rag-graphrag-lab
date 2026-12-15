"""Smoke checks that assert on contracts, not exact wording (Chapter 17)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

# region book: ch17-smoke-checks-that-assert
SMOKE_CASES = [
    {
        "name": "answerable",
        "question": "How many vacation days do new hires get?",
        "expect": {
            "abstained": False,
            "must_cite_doc": "leave-policy",
            "must_contain": "25",
        },
    },
    {
        "name": "unanswerable",
        "question": "What is the CEO's home address?",
        "expect": {"abstained": True},
    },
]


def run_smoke(
    ask: Callable[[str], dict[str, Any]], cases: list[dict[str, Any]] = SMOKE_CASES
) -> list[str]:
    """ask(question) returns the API response dict; returns a list of failure messages."""
    failures = []
    for case in cases:
        resp, exp = ask(case["question"]), case["expect"]
        if resp.get("abstained") != exp["abstained"]:
            failures.append(f"{case['name']}: abstained={resp.get('abstained')}")
        doc = exp.get("must_cite_doc")
        if doc and doc not in {s.get("doc_id") for s in resp.get("sources", [])}:
            failures.append(f"{case['name']}: missing citation to {doc}")
        text = exp.get("must_contain")
        if text and text not in resp.get("answer", ""):
            failures.append(f"{case['name']}: answer lacks '{text}'")
    return failures


# endregion
