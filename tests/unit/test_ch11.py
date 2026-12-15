"""Chapter 11: advanced retrieval techniques."""

import json

import numpy as np

from raglab.advanced.agentic import (
    adaptive_plan,
    agentic_retrieve,
    iterative_retrieve,
    self_rag_answer,
)
from raglab.advanced.corrective import CragAction, corrective_retrieve
from raglab.advanced.hierarchy import (
    hierarchical_retrieve,
    merge_windows,
    parent_document_retrieve,
    recursive_retrieve,
    sentence_window,
    small_to_big,
)
from raglab.advanced.multimodal import (
    ModalItem,
    choose_context_strategy,
    mixed_modality_search,
)
from raglab.advanced.multivector import build_multi_vector_index, multi_vector_search
from raglab.advanced.raptor import build_raptor_tree, collapsed_tree_search, kmeans
from raglab.advanced.self_query import FieldFilter, self_query
from raglab.core.types import Chunk
from raglab.graph.builder import triples_to_sentences
from raglab.graph.global_search import global_search


def hit(id_, text="", score=0.0, **metadata):
    return {"id": id_, "text": text, "score": score, "metadata": metadata}


class TableEmbedder:
    """Looks vectors up in a table; unknown texts map to the zero vector."""

    def __init__(self, table, dimension=2):
        self.table, self.dimension, self.name = table, dimension, "table"

    def embed_documents(self, texts):
        return [list(self.table.get(t, [0.0] * self.dimension)) for t in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def test_parent_document_dedup():
    hits = [
        hit("c1", score=0.7, parent_id="p1"),
        hit("c2", score=0.9, parent_id="p1"),
        hit("c3", score=0.8, parent_id="p2"),
    ]
    out = parent_document_retrieve("q", lambda q, k: hits, {"p1": "P1", "p2": "P2"})
    assert [o.parent_id for o in out] == ["p1", "p2"]
    assert out[0].matched_child == "c2" and out[0].text == "P1"


def test_small_to_big_budget():
    seq = [f"w{i}" for i in range(10)]
    count = lambda t: 1
    assert small_to_big(5, seq, budget_tokens=3, count_tokens=count) == "w4 w5 w6"
    assert small_to_big(0, seq, 2, count_tokens=count) == "w0 w1"


def test_hierarchical_fallback():
    calls = []

    def chunks(q, k, doc_ids=None):
        calls.append(doc_ids)
        return []

    hierarchical_retrieve(
        "q", lambda q, n: [{"id": "a", "text": "", "doc_id": "a", "score": 0.9}], chunks
    )
    hierarchical_retrieve(
        "q", lambda q, n: [{"id": "a", "text": "", "doc_id": "a", "score": 0.1}], chunks
    )
    assert calls == [["a"], None]


def test_recursive_follows_refs_and_terminates():
    nodes = {
        "12.3": hit("12.3", "Liability is subject to Schedule B."),
        "B": hit("B", "Cap is 2x fees. See Clause 12.3."),
    }
    resolve = lambda node, kind, ref: nodes.get(ref)
    out = recursive_retrieve("q", lambda q: [nodes["12.3"]], resolve)
    assert [(n["id"], depth) for n, depth in out] == [("12.3", 0), ("B", 1)]


def test_sentence_windows():
    assert sentence_window(10, 1, 2) == (0, 4)
    assert merge_windows([(5, 9), (0, 4), (3, 6)]) == [(0, 9)]


def test_multi_vector():
    table = {"raw table": [1, 0], "summary": [0.5, 0.5], "q1": [0, 1]}
    llm = lambda p: "summary" if p.startswith("Summarize") else "q1"
    entries = build_multi_vector_index(
        [Chunk("t", "d", "raw table")], llm, TableEmbedder(table)
    )
    assert {e.kind for e in entries} == {"text", "summary", "question"}
    assert multi_vector_search([0, 1], entries)[0] == ("t", 1.0)


def test_self_query_validation():
    reply = {
        "query": "outage postmortem",
        "filters": [
            {"field": "year", "op": "eq", "value": "2024"},
            {"field": "severity", "op": "eq", "value": "high"},
            {"field": "team", "op": "in", "value": "payments"},
            {"field": "team", "op": "drop table", "value": "x"},
        ],
    }
    q, f = self_query("2024 outage postmortems", lambda p: json.dumps(reply))
    assert q == "outage postmortem"
    assert FieldFilter("year", "eq", 2024) in f
    assert all(x.field in {"year", "team"} and x.op != "drop table" for x in f)
    assert self_query("raw", lambda p: "oops") == ("raw", [])


def test_global_search_map_reduce():
    def llm(p):
        if p.startswith("Combine"):
            return "final"
        return "SCORE: 80\npartial" if "useful" in p else "SCORE: 0\nnothing"

    assert global_search("q", ["useful one", "noise"], llm) == "final"
    assert global_search("q", ["noise"], llm).startswith("No community")
    assert triples_to_sentences([("Acme", "SUPPLIES", "Bolt")]) == ["Acme supplies Bolt."]


def test_raptor_tree_levels():
    chunks = [Chunk(f"{g}{i}", "d", f"{g} {i}") for g in "ab" for i in range(4)]
    base = {"a": [1.0, 0.0, 0.0], "b": [0.0, 1.0, 0.0]}

    class Embed:
        dimension, name = 3, "toy"

        def embed_documents(self, texts):
            return [
                list(np.array(base.get(t.split()[0], [0, 0, 1.0])) + 0.01 * (i % 3))
                for i, t in enumerate(texts)
            ]

        def embed_query(self, text):
            return self.embed_documents([text])[0]

    tree = build_raptor_tree(
        chunks, Embed(), lambda texts: "summary of " + str(len(texts)), branching=4
    )
    levels = {n.level for n in tree}
    assert 0 in levels and 1 in levels
    assert all(len(n.vector) == 3 for n in tree)
    picked = collapsed_tree_search([1, 0, 0], tree, budget_tokens=4)
    assert picked and picked[0].text.startswith("a")
    assert len(set(kmeans(np.eye(3), 3))) == 3


def test_agentic_loop_bounds():
    replies = iter(
        [
            json.dumps({"tool": "sql", "input": "acme"}),
            json.dumps({"tool": "sql", "input": "acme"}),
        ]
    )
    out = agentic_retrieve(
        "q",
        lambda p: next(replies),
        {"sql": lambda a: [hit("1", "plan")]},
        {"sql": "lookup"},
    )
    assert (
        out.stop_reason == "repeated call"
        and len(out.evidence) == 1
        and len(out.steps) == 1
    )
    out = agentic_retrieve("q", lambda p: json.dumps({"tool": "finish"}), {}, {})
    assert out.stop_reason == "finish" and out.steps == []


def test_iterative_retrieve():
    replies = iter(["office of Priya", "DONE"])
    retr = {"q": [hit("1", "Priya manages")], "office of Priya": [hit("2", "SG")]}.get
    evidence, queries = iterative_retrieve("q", lambda p: next(replies), retr)
    assert [e["id"] for e in evidence] == ["1", "2"] and queries == ["q", "office of Priya"]


def test_adaptive_and_crag():
    assert adaptive_plan("hi", lambda q: "no_retrieval").retrieve is False
    assert adaptive_plan("x", lambda q: "weird").name == "single"
    docs = [hit("g", "good"), hit("m", "meh")]
    grade = lambda q, t: {"good": 0.9, "meh": 0.5, "bad": 0.1, "web": 0.8}[t]
    web = lambda q: [hit("w", "web")]
    assert corrective_retrieve("q", lambda q: docs, grade, web).action is CragAction.CORRECT
    assert (
        corrective_retrieve("q", lambda q: [hit("m", "meh")], grade, web).action
        is CragAction.AMBIGUOUS
    )
    r = corrective_retrieve("q", lambda q: [hit("b", "bad")], grade, web)
    assert r.action is CragAction.INCORRECT and [e["id"] for e in r.evidence] == ["w"]


def test_self_rag_retries_then_abstains():
    def llm(p):
        if p.startswith(("Does answering", "Is this passage")):
            return "yes"
        if p.startswith("Is every claim"):
            return "no"
        return "answer"

    out = self_rag_answer("q", llm, lambda q: [hit("1", "ctx")])
    assert out.supported is False
    direct = self_rag_answer(
        "2+2", lambda p: "no" if p.startswith("Does") else "4", lambda q: []
    )
    assert (direct.answer, direct.retrieved, direct.supported) == ("4", False, None)


def test_long_context_and_multimodal():
    assert choose_context_strategy(10_000, 200_000) == "stuff"
    assert choose_context_strategy(1_000_000, 200_000) == "documents"
    assert choose_context_strategy(100_000_000, 200_000) == "chunks"
    items = [ModalItem(str(i), "text", [1, 0]) for i in range(5)]
    items.append(ModalItem("img", "image", [0.6, 0.8]))
    out = mixed_modality_search([1, 0], items, k=3)
    assert len(out) == 3 and "img" in [item.id for item, _ in out]
