"""Tests for v2/ch14_structured (Chapter 14, Structured Output and Schema Validation)."""

import json

import pytest
from pydantic import BaseModel, ValidationError

from raglab.core.errors import ProviderError
from raglab.structured.evaluate import evaluate_structured
from raglab.structured.parsing import (
    extract_json,
    loads_lenient,
    parse_output,
    run_tool_call,
    serialize,
)
from raglab.structured.providers import native_or_fallback, response_format, tool_definition
from raglab.structured.repair import (
    classify_failure,
    close_open_json,
    generate_structured,
    repair_json,
)
from raglab.structured.schemas import (
    ContactExtraction,
    Invoice,
    LeaveDecision,
    RAGAnswer,
    TicketTriage,
    check_citations,
    export_schema,
    load_answer,
    schema_name,
    to_strict_schema,
)
from raglab.structured.streaming import parse_partial, stream_fields

GOOD = {
    "answer": "Two months [S1].",
    "confidence": "high",
    "claims": [
        {
            "text": "Two months",
            "citations": [{"source_id": "S1", "quote": "two months notice"}],
        }
    ],
}


def test_extract_json():
    text = 'Sure!\n```json\n{"a": "b}", "c": [1, 2]}\n```\nthanks'
    assert json.loads(extract_json(text)) == {"a": "b}", "c": [1, 2]}
    assert extract_json("no json here") is None
    with pytest.raises(ValueError):
        loads_lenient("nothing")


def test_strict_schema():
    s = export_schema(RAGAnswer)
    assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])
    assert all("default" not in p for p in s["properties"].values())
    assert (
        schema_name(RAGAnswer) == "RAGAnswer_v2"
        and schema_name(TicketTriage) == "TicketTriage"
    )
    nested = to_strict_schema(
        {
            "type": "object",
            "properties": {
                "x": {
                    "type": "object",
                    "properties": {"y": {"type": "string", "default": "z"}},
                }
            },
        }
    )
    assert nested["properties"]["x"]["required"] == ["y"]


def test_models_validate():
    assert RAGAnswer.model_validate(GOOD).claims[0].citations[0].source_id == "S1"
    bad = json.loads(json.dumps(GOOD))
    bad["claims"][0]["citations"][0]["source_id"] = "source 2"
    with pytest.raises(ValidationError):
        RAGAnswer.model_validate(bad)
    with pytest.raises(ValidationError):
        RAGAnswer.model_validate({**GOOD, "reasoning": "x"})
    ok = LeaveDecision.model_validate(
        {
            "days_requested": "5",
            "approved": True,
            "start": "2025-07-01",
            "end": "2025-07-05",
        }
    )
    assert ok.days_requested == 5
    with pytest.raises(ValidationError):
        LeaveDecision.model_validate(
            {
                "days_requested": 5,
                "approved": "yes",
                "start": "2025-07-01",
                "end": "2025-07-05",
            }
        )
    with pytest.raises(ValidationError):
        LeaveDecision.model_validate(
            {
                "days_requested": 5,
                "approved": True,
                "start": "2025-07-01",
                "end": "2025-06-28",
            }
        )
    with pytest.raises(ValidationError):
        ContactExtraction.model_validate({"name": "A"})  # nullable but required key
    inv = {
        "invoice_number": "1",
        "supplier": {"street": "s", "city": "c", "country": "NL"},
        "items": [{"description": "d", "quantity": 2, "unit_price": 10}],
        "total": 20,
    }
    assert Invoice.model_validate(inv).total == 20
    with pytest.raises(ValidationError):
        Invoice.model_validate({**inv, "total": 25})
    with pytest.raises(ValidationError):
        TicketTriage.model_validate(
            {"category": "billing issue", "priority": "low", "needs_human": False}
        )


def test_citation_check_and_upgrade():
    ans = RAGAnswer.model_validate(GOOD)
    assert check_citations(ans, {"S1": "We require Two  Months notice."}) == []
    assert check_citations(ans, {"S1": "three months"}) == [
        "claims.0: quote not found in S1"
    ]
    assert check_citations(ans, {}) == ["claims.0: unknown source S1"]
    old = json.dumps({"answer": "x", "sources": ["S1"]})
    up = load_answer(old)
    assert up.schema_version == "2" and up.claims[0].citations[0].source_id == "S1"


class Args(BaseModel):
    amount: float


def test_tool_call_validation():
    reg = {"refund": (Args, lambda a: a.amount * 2)}
    assert run_tool_call(
        {"name": "refund", "arguments": {"amount": 5}}, reg, {"refund"}
    ) == {"result": 10}
    assert (
        "not permitted"
        in run_tool_call({"name": "refund", "arguments": {}}, reg, set())["error"]
    )
    assert (
        run_tool_call({"name": "refund", "arguments": {"amount": "x"}}, reg, {"refund"})[
            "error"
        ]
        == "invalid arguments"
    )
    assert "unknown" in run_tool_call({"name": "drop"}, reg, {"drop"})["error"]


def test_parse_output_and_serialize():
    r = parse_output("```json\n" + json.dumps(GOOD) + "\n```", RAGAnswer)
    assert r.ok and json.loads(serialize(r.value))["confidence"] == "high"
    r = parse_output('{"answer": "x"}', RAGAnswer)
    assert not r.ok and any(e.startswith("confidence") for e in r.errors)
    assert parse_output("nope", RAGAnswer).errors == ["no JSON object found in the output"]


def test_repair_and_classify():
    assert json.loads(repair_json("{'a': 1}".replace("'", '"') + "")) == {"a": 1}
    assert json.loads(repair_json('{"a": True, "b": None, "c": [1, 2,],}')) == {
        "a": True,
        "b": None,
        "c": [1, 2],
    }
    assert json.loads(repair_json('{"category": "billing", "products": ["payroll",')) == {
        "category": "billing",
        "products": ["payroll"],
    }
    assert close_open_json('{"a": "b') == '{"a": "b"}'
    assert classify_failure("length", None) == "truncated"
    assert classify_failure("stop", parse_output("x", RAGAnswer)) == "no_json"
    assert classify_failure("stop", parse_output("{}", RAGAnswer)) == "invalid"


def test_generate_structured_retries_with_feedback():
    prompts = []
    outputs = iter(['{"answer": "x"}', json.dumps(GOOD)])

    def llm(p):
        prompts.append(p)
        return next(outputs)

    _obj, attempts = generate_structured("extract", llm, RAGAnswer)
    assert attempts == 2 and "confidence" in prompts[1]
    with pytest.raises(ValueError):
        generate_structured("extract", lambda p: "nope", RAGAnswer, max_attempts=2)


def test_partial_streaming():
    assert parse_partial('{"answer": "Two mon') == {"answer": "Two mon"}
    assert parse_partial('{"a": 1, "b') == {"a": 1}
    assert parse_partial('{"a": tr') == {}
    assert parse_partial("") is None
    chunks = ['{"answer": "Hi', ' there", "confidence": "hi', 'gh"}']
    events = list(stream_fields(chunks))
    assert ("answer", "Hi there", True) in events and events[-1] == (
        "confidence",
        "high",
        True,
    )


def test_providers_and_eval():
    rf = response_format(TicketTriage)
    assert (
        rf["json_schema"]["strict"] is True and rf["json_schema"]["name"] == "TicketTriage"
    )
    assert tool_definition(TicketTriage, "triage")["input_schema"]["type"] == "object"

    def boom():
        raise ProviderError("provider down", provider="x", retryable=True)

    assert native_or_fallback(boom, lambda: "fallback") == "fallback"
    gold = [
        {"category": "billing", "priority": "high"},
        {"category": "bug", "priority": "low"},
    ]
    outs = [
        json.dumps({"category": "billing", "priority": "high", "needs_human": False}),
        json.dumps({"category": "bug", "priority": "high", "needs_human": True}),
    ]
    rep = evaluate_structured([*outs, "garbage"], [*gold, {"category": "x"}], TicketTriage)
    assert rep["schema_valid_rate"] == 2 / 3 and rep["exact_match"] == 1 / 3
    assert (
        rep["field_accuracy"]["category"] == 2 / 3
        and rep["field_accuracy"]["priority"] == 1 / 3
    )
