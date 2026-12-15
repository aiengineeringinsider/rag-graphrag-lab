"""Schema validity and per-field accuracy over a gold set (Chapter 14)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from raglab.structured.parsing import parse_output


# region book: ch14-validity-per-field-accuracy
def _equal(pred: Any, gold: Any, tol: float = 0.01) -> bool:
    if isinstance(gold, float) or isinstance(pred, float):
        try:
            return abs(float(pred) - float(gold)) <= tol
        except (TypeError, ValueError):
            return False
    if isinstance(gold, str) and isinstance(pred, str):
        return " ".join(pred.lower().split()) == " ".join(gold.lower().split())
    if (
        isinstance(gold, list)
        and isinstance(pred, list)
        and all(isinstance(g, str) for g in gold)
    ):
        return {p.lower() for p in pred if isinstance(p, str)} == {g.lower() for g in gold}
    return bool(pred == gold)


def evaluate_structured(
    outputs: list[str], golds: list[dict[str, Any]], model: type[BaseModel]
) -> dict[str, Any]:
    """Parse and validity rates, per-field accuracy, and whole-object exact match."""
    n = len(outputs)
    valid, exact = 0, 0
    field_hits: dict[str, int] = dict.fromkeys(model.model_fields, 0)
    for raw, gold in zip(outputs, golds, strict=False):
        result = parse_output(raw, model)
        if result.value is None:
            continue
        valid += 1
        pred = result.value.model_dump(mode="json")
        hits = {f: _equal(pred.get(f), gold.get(f)) for f in gold}
        for f, ok in hits.items():
            field_hits[f] = field_hits.get(f, 0) + int(ok)
        exact += int(all(hits.values()))
    return {
        "n": n,
        "schema_valid_rate": valid / n if n else 0.0,
        "exact_match": exact / n if n else 0.0,
        "field_accuracy": {f: h / n if n else 0.0 for f, h in field_hits.items()},
    }


# endregion
