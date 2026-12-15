"""Tests for raglab.graphrag retrieval (Chapter 22, GraphRAG retrieval and evaluation).

No model, database or network is needed: every LLM and embedder is a small fake.
"""

import json

import pytest

from raglab.embeddings.similarity import cosine_similarity as cosine
from raglab.graphrag.communities import Community
from raglab.graphrag.drift import drift_search
from raglab.graphrag.evaluation import CRITERIA, binomial_two_sided_p, judge_pair, win_rate
from raglab.graphrag.extraction import Entity, Relation
from raglab.graphrag.global_search import (
    batch_reports,
    dynamic_select,
    filter_reports_for_user,
    map_reduce_global,
)
from raglab.graphrag.graph_build import build_graph
from raglab.graphrag.hybrid import (
    guard_generated_cypher,
    heuristic_route,
    hybrid_graph_vector,
)
from raglab.graphrag.local import link_entities, local_search, local_search_context
from raglab.graphrag.reports import CommunityReport
from raglab.retrieval.fusion import rrf_fuse


def report(cid, title, rating=5.0, level=0):
    return CommunityReport(cid, level, title, f"{title} summary", rating)


def graph():
    ents = {
        "ACME": Entity("ACME", "ORGANIZATION", ["Acme makes robots"], {"c1", "c2"}),
        "BOLT": Entity("BOLT", "ORGANIZATION", ["Bolt supplies Acme"], {"c2"}),
        "CORA": Entity("CORA", "PERSON", ["Cora runs Bolt"], {"c3"}),
    }
    rels = [
        Relation("ACME", "BOLT", "buys parts from", 8, {"c2"}),
        Relation("BOLT", "CORA", "led by", 3, {"c3"}),
    ]
    return build_graph(ents, rels)


def test_link_entities_ranks_by_cosine():
    vectors = {"ACME": [1.0, 0.0], "BOLT": [0.7, 0.7], "CORA": [0.0, 1.0]}
    assert link_entities("q", lambda q: [1.0, 0.1], vectors, top_k=2) == ["ACME", "BOLT"]
    assert cosine([1, 0], [0, 1]) == 0.0


def test_local_context_respects_budget_and_order():
    g = graph()
    communities = [Community(0, 0, ["ACME", "BOLT"]), Community(1, 0, ["CORA"])]
    reports = {0: report(0, "Supply chain", 7), 1: report(1, "People", 9)}
    chunks = {"c1": "Acme overview", "c2": "Acme buys from Bolt", "c3": "Cora bio"}
    ctx = local_search_context(
        ["ACME", "BOLT"], g, communities, reports, chunks, max_tokens=400
    )
    assert ctx["reports"][0].startswith("# Supply chain")
    assert ctx["sources"][0].startswith("[c2]")  # mentions both linked entities
    assert ctx["relations"][0].startswith("ACME -- BOLT")
    tiny = local_search_context(["ACME"], g, communities, reports, chunks, max_tokens=4)
    assert tiny["sources"] == [] and tiny["reports"] == []
    answer = local_search("q", lambda p: "Sources: [c2]" if "[c2]" in p else "?", ctx)
    assert answer == "Sources: [c2]"


def test_batches_cover_every_report_once():
    reports = [report(i, f"R{i}") for i in range(7)]
    batches = batch_reports(reports, max_tokens=12, seed=3)
    ids = sorted(r.community_id for b in batches for r in b)
    assert ids == list(range(7)) and len(batches) > 1


def test_global_map_reduce_drops_zero_scores():
    reports = [report(i, f"R{i}") for i in range(4)]
    seen = []

    def llm(prompt):
        if prompt.startswith("Combine"):
            seen.append(prompt)
            return "final"
        points = [
            {"description": "useful point", "score": 80},
            {"description": "noise", "score": 0},
        ]
        return json.dumps({"points": points})

    result = map_reduce_global("themes?", reports, llm, map_tokens=10)
    assert result.answer == "final" and result.map_calls >= 2
    assert all(score > 0 for score, _ in result.points)
    assert "noise" not in seen[0]
    empty = map_reduce_global("q", reports, lambda p: '{"points": []}')
    assert "does not answer" in empty.answer


def test_dynamic_selection_prunes_subtrees():
    tree = [
        Community(0, 0, ["a", "b"], None, [2, 3]),
        Community(1, 0, ["c"], None, []),
        Community(2, 1, ["a"], 0),
        Community(3, 1, ["b"], 0),
    ]
    reports = {c.id: report(c.id, f"R{c.id}", level=c.level) for c in tree}
    ratings = {"R0": "4", "R1": "0", "R2": "3", "R3": "0"}
    llm = lambda p: next(v for k, v in ratings.items() if f"# {k}\n" in p)
    selected, calls = dynamic_select("q", tree, reports, llm)
    assert selected == [2] and calls == 4
    kept, _ = dynamic_select("q", tree, reports, llm, keep_parent=True)
    assert kept == [0, 2]


def test_report_acl_requires_every_source():
    reports = {0: report(0, "Open"), 1: report(1, "Mixed"), 2: report(2, "Unknown")}
    chunks = {0: {"pub1"}, 1: {"pub1", "hr7"}}
    assert list(filter_reports_for_user(reports, chunks, {"pub1"})) == [0]


def test_drift_builds_question_tree():
    reports = [report(0, "Robots"), report(1, "Weather")]
    vectors = {0: [1.0, 0.0], 1: [0.0, 1.0]}

    def llm(prompt):
        if prompt.startswith("Write a short passage"):
            return "robots"
        if prompt.startswith("Combine"):
            return "final answer"
        if "# Robots" in prompt:
            return json.dumps(
                {
                    "answer": "primer",
                    "score": 60,
                    "follow_ups": ["who builds them?", "where?"],
                }
            )
        return json.dumps({"answer": "detail", "score": 70, "follow_ups": ["more?"]})

    embed = lambda text: [1.0, 0.0] if "robot" in text else [0.0, 1.0]
    final, root, calls = drift_search(
        "robots?",
        llm,
        embed,
        reports,
        vectors,
        local=lambda q: f"context for {q}",
        top_k=1,
        max_follow_ups=2,
        depth=2,
    )
    assert final == "final answer" and root.answer == "primer"
    assert len(root.children) == 2 and len(root.children[0].children) == 1
    assert len(root.walk()) == 5 and calls == 2 + 4 + 1


def test_router_and_rrf():
    known = {"Acme", "Bolt"}
    assert heuristic_route("What are the main themes in the reports?", known) == "global"
    assert heuristic_route("How is Acme connected to Bolt?", known) == "local"
    assert heuristic_route("How many suppliers does Acme have?", known) == "cypher"
    assert heuristic_route("When was the refund policy updated?", known) == "vector"
    assert rrf_fuse([["a", "b", "c"], ["c", "a", "d"]])[:2] == ["a", "c"]
    fused = hybrid_graph_vector(
        "q", lambda q, k: ["c1", "c2"], lambda q, k: ["c3", "c1"], top_k=2
    )
    assert fused[0] == "c1"


def test_cypher_guard():
    ok = "MATCH (o:Org {name: 'Acme'})-[:SUPPLIES]->(p) RETURN p.name LIMIT 500"
    assert guard_generated_cypher(ok).endswith("LIMIT 100")
    assert guard_generated_cypher("MATCH (n {note: 'delete me'}) RETURN n LIMIT 5")
    for bad in [
        "MATCH (n) DETACH DELETE n LIMIT 1",
        "MATCH (n) RETURN n",
        "MATCH (n) SET n.x = 1 RETURN n LIMIT 1",
        "CALL apoc.load.json('http://x') YIELD value RETURN value LIMIT 1",
        "MATCH (n) RETURN n LIMIT 1; MATCH (m) DELETE m",
    ]:
        with pytest.raises(ValueError):
            guard_generated_cypher(bad)


def test_judge_needs_both_orders_to_agree():
    always_first = lambda p: "1 because it is first"
    assert judge_pair("q", "a", "b", "diversity", always_first) == "inconsistent"
    prefers_long = lambda p: "1" if p.index("LONG") < p.index("short") else "2"
    assert judge_pair("q", "LONG answer", "short", "comprehensiveness", prefers_long) == "a"
    assert set(CRITERIA) == {"comprehensiveness", "diversity", "empowerment", "directness"}


def test_win_rate_and_sign_test():
    stats = win_rate(["a"] * 7 + ["b"] * 2 + ["tie"] * 2 + ["inconsistent"])
    assert stats["win_rate"] == pytest.approx(8 / 11, abs=1e-3)
    assert stats["consistency"] == pytest.approx(11 / 12, abs=1e-3)
    assert binomial_two_sided_p(5, 10) == 1.0
    assert binomial_two_sided_p(10, 10) == pytest.approx(2 / 1024)
