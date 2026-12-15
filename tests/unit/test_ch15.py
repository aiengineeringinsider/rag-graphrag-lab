"""Tests for v2/ch15_conversational (Chapter 15, Conversational and Agentic RAG)."""

import json

import pytest

from raglab.conversation.context import allocate_turn, assemble_turn
from raglab.conversation.memory import (
    HistoryBuffer,
    LongTermMemory,
    RollingSummary,
    Turn,
    recall,
)
from raglab.conversation.planning import execute_plan, multi_hop_answer, parse_plan
from raglab.conversation.privacy import forget_user, purge_older_than, redact
from raglab.conversation.resolve import (
    condense,
    conversational_retrieve,
    is_follow_up,
    resolve_ordinals,
)
from raglab.conversation.session import SessionError, SessionStore

VEC = {
    "contractor": [1, 0, 0],
    "leave": [0.95, 0.1, 0],
    "short": [0, 0, 1],
    "k8s": [0, 1, 0],
}
embed = lambda t: VEC.get(t.split()[0], [0.1, 0.1, 0.1])


def test_history_buffer_evicts():
    buf = HistoryBuffer(max_turns=2)
    assert buf.add(Turn("user", "a")) == []
    buf.add(Turn("assistant", "b"))
    evicted = buf.add(Turn("user", "c"))
    assert [t.content for t in evicted] == ["a"] and [t.content for t in buf.recent(5)] == [
        "b",
        "c",
    ]


def test_long_term_memory_and_recall():
    mem = LongTermMemory(embed)
    a = mem.remember("u1", "contractor status", "fact", "t1")
    assert mem.remember("u1", "Contractor status", "fact", "t2") is a
    mem.remember("u1", "short answers please", "preference", "t3")
    mem.remember("u1", "k8s training", "fact", "t4")
    mem.remember("u2", "contractor other user", "fact", "t5")
    got = [m.text for m, _ in recall(mem, "u1", "leave days left", k=3)]
    assert got[0] == "contractor status" and "short answers please" in got
    assert "k8s training" not in got and "contractor other user" not in got
    assert mem.forget("u1") == 3 and mem.list("u1") == []


def test_rolling_summary_bounds():
    s = RollingSummary(lambda p: "word " * 500, max_words=10)
    assert s.update([]) == ""
    assert len(s.update([Turn("user", "hi")]).split()) == 10


def test_allocation_and_assembly():
    words = lambda t: len(t.split())
    out = allocate_turn(
        5, [("q", ["a b"]), ("sources", ["c d", "e f g"]), ("history", ["h"])], words
    )
    assert out == {"q": ["a b"], "sources": ["c d"], "history": ["h"]}
    msgs = assemble_turn("q?", "<sources/>", "sum", [("user", "hi")], ["is contractor"])
    assert "<user_memory>" in msgs[1]["content"] and msgs[-1]["content"].endswith(
        "Question: q?"
    )


def test_condense_and_guard():
    recent = [
        ("user", "What is the parental leave policy for employees?"),
        ("assistant", "16 weeks"),
    ]
    llm = lambda p: "What is the parental leave policy for contractors?"
    assert condense("What about contractors?", recent, llm) == llm("")
    assert (
        condense("What about contractors?", recent, lambda p: "")
        == "What about contractors?"
    )
    assert (
        condense("What about contractors?", recent, lambda p: "Tell me about pensions")
        == "What about contractors?"
    )
    long_q = (
        "Explain the complete procedure for requesting sabbatical approval from finance"
    )
    assert condense(long_q, recent, lambda p: "x") == long_q  # standalone, no call
    assert not is_follow_up("anything", has_history=False)


def test_ordinals():
    assert resolve_ordinals(
        "Does the second one include SSO?", ["Basic", "Team", "Ent"]
    ) == ("Does Team include SSO?", True)
    assert resolve_ordinals("the fifth one?", ["a"]) == ("the fifth one?", False)
    assert (
        resolve_ordinals("Does the last plan have SSO", ["a", "b"])[0] == "Does b have SSO"
    )


def test_conversational_retrieve_sticky_filters():
    seen = {}

    def retrieve(q, f):
        seen["f"] = f
        return [{"doc_id": "x", "score": 0.50}, {"doc_id": "y", "score": 0.52}]

    session = {"filters": {"version": "4.2"}, "last_doc_ids": ["x"]}
    _q, hits = conversational_retrieve(
        "and audit logs?",
        session,
        lambda q: "audit logs in 4.2",
        retrieve,
        new_filters={"region": "eu"},
    )
    assert seen["f"] == {"version": "4.2", "region": "eu"} and hits[0]["doc_id"] == "x"
    assert session["last_doc_ids"] == ["x", "y"]


def test_sessions():
    now = [0.0]
    store = SessionStore(ttl_s=10, clock=lambda: now[0])
    sid = store.create("u1", "t1")
    store.get(sid, "u1", "t1")["k"] = 1
    with pytest.raises(SessionError):
        store.get(sid, "u2", "t1")
    now[0] = 9
    assert store.get(sid, "u1", "t1") == {"k": 1}  # slides expiry to 19
    now[0] = 20
    with pytest.raises(SessionError):
        store.get(sid, "u1", "t1")
    store.create("u1", "t1")
    assert store.delete_user("u1") == 1


def test_plans():
    plan = json.dumps(
        [
            {"tool": "sql", "input": "count p1"},
            {"tool": "search", "input": "sla for {step1}"},
        ]
    )
    steps = parse_plan(plan, {"sql", "search"})
    out = execute_plan(steps, {"sql": lambda x: "3", "search": lambda x: f"found: {x}"})
    assert out == ["3", "found: sla for 3"]
    with pytest.raises(ValueError):
        parse_plan(json.dumps([{"tool": "rm", "input": "x"}]), {"sql"})
    with pytest.raises(ValueError):
        parse_plan(json.dumps([{"tool": "sql", "input": "{step1}"}]), {"sql"})


def test_multi_hop():
    steps = iter(["NEXT: who owns billing", "NEXT: approver of Payments", "FINAL: Dana"])
    r = multi_hop_answer(
        "q",
        lambda p: next(steps),
        lambda q: {"who owns billing": "Payments [S2]"}.get(q, "Dana [S5]"),
    )
    assert r["answer"] == "Dana" and len(r["hops"]) == 2 and r["stop"] == "final"
    r = multi_hop_answer("q", lambda p: "NEXT: x", lambda q: "INSUFFICIENT_EVIDENCE")
    assert r["stop"] == "hop_unanswerable"


def test_langgraph_workflow():
    pytest.importorskip("langgraph")
    from raglab.conversation.graph import build_rag_graph

    docs = {"remote work equipment": [{"text": "allowance 300"}]}
    app = build_rag_graph(
        lambda q: docs.get(q, [{"text": "noise"}]),
        lambda q, d: d["text"] != "noise",
        lambda q, ds: f"answer from {len(ds)}",
        lambda q, n: "remote work equipment",
    )
    cfg = {"configurable": {"thread_id": "s1"}}
    out = app.invoke({"question": "home office chair"}, cfg)
    assert out["answer"] == "answer from 1" and out["attempts"] == 2
    app2 = build_rag_graph(
        lambda q: [], lambda q, d: True, lambda q, ds: "x", lambda q, n: q
    )
    out2 = app2.invoke({"question": "q"}, {"configurable": {"thread_id": "s2"}})
    assert out2["stop"] == "no_relevant_documents" and out2["attempts"] == 2


def test_privacy():
    assert redact("mail a.b@x.com or +1 (555) 123-4567") == "mail [EMAIL] or [PHONE]"

    def bad(u):
        raise RuntimeError("down")

    r = forget_user("u1", {"sessions": lambda u: 2, "cache": bad})
    assert r["deleted"] == {"sessions": 2} and not r["complete"] and "cache" in r["failed"]
    items = {"a": {"created": 0}, "b": {"created": 95}}
    assert purge_older_than(items, 10, now=100) == 1 and list(items) == ["b"]
