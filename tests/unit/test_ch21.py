"""Tests for raglab.graphrag indexing (Chapter 21, GraphRAG indexing).

No model, database or network is needed: every LLM is a small fake.
"""

import json

import pytest

from raglab.graphrag.communities import (
    Community,
    communities_by_node,
    hierarchical_leiden,
    is_connected,
    leiden,
    louvain,
    modularity,
)
from raglab.graphrag.cost import PilotStats, chunk_count, estimate_index_cost
from raglab.graphrag.extraction import (
    Entity,
    Relation,
    build_extraction_prompt,
    extract_with_gleaning,
    parse_extraction,
)
from raglab.graphrag.graph_build import (
    build_graph,
    largest_connected_component,
    summarize_descriptions,
)
from raglab.graphrag.incremental import (
    affected_communities,
    chunk_fingerprint,
    diff_chunks,
    plan_report_refresh,
    remove_chunk_provenance,
)
from raglab.graphrag.reports import (
    community_context,
    generate_reports,
    parse_report,
    report_source_chunks,
)
from raglab.graphrag.resolution import (
    UnionFind,
    apply_resolution,
    normalize_name,
    resolve_entities,
)

# Zachary's karate club, 34 members and 78 ties (Zachary, 1977), 1-indexed.
KARATE = {
    1: [2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 18, 20, 22, 32],
    2: [3, 4, 8, 14, 18, 20, 22, 31],
    3: [4, 8, 9, 10, 14, 28, 29, 33],
    4: [8, 13, 14],
    5: [7, 11],
    6: [7, 11, 17],
    7: [17],
    9: [31, 33, 34],
    10: [34],
    14: [34],
    15: [33, 34],
    16: [33, 34],
    19: [33, 34],
    20: [34],
    21: [33, 34],
    23: [33, 34],
    24: [26, 28, 30, 33, 34],
    25: [26, 28, 32],
    26: [32],
    27: [30, 34],
    28: [34],
    29: [32, 34],
    30: [33, 34],
    31: [33, 34],
    32: [33, 34],
    33: [34],
}


def karate():
    adj = {}
    for a, row in KARATE.items():
        for b in row:
            adj.setdefault(a, {})[b] = 1.0
    return adj


def two_triangles():
    return {
        "a": {"b": 1, "c": 1},
        "b": {"c": 1},
        "c": {"d": 1},
        "d": {"e": 1, "f": 1},
        "e": {"f": 1},
    }


def ring_of_cliques(n_cliques=30, size=5):
    adj = {}
    for i in range(n_cliques):
        nodes = [(i, j) for j in range(size)]
        for x in range(size):
            for y in range(x + 1, size):
                adj.setdefault(nodes[x], {})[nodes[y]] = 1.0
        adj.setdefault((i, 0), {})[((i + 1) % n_cliques, 1)] = 1.0
    return adj


def groups(partition):
    out = {}
    for node, c in partition.items():
        out.setdefault(c, set()).add(node)
    return sorted(out.values(), key=lambda g: sorted(map(str, g)))


def test_karate_fixture_size():
    adj = karate()
    assert sum(len(r) for r in adj.values()) == 78
    assert len(set(adj) | {b for r in adj.values() for b in r}) == 34


def test_modularity_two_triangles():
    q = modularity(two_triangles(), {"a": 0, "b": 0, "c": 0, "d": 1, "e": 1, "f": 1})
    assert q == pytest.approx(5 / 14)
    assert modularity(two_triangles(), dict.fromkeys("abcdef", 0)) == pytest.approx(0.0)


def test_leiden_and_louvain_split_two_triangles():
    for algo in (leiden, louvain):
        assert groups(algo(two_triangles())) == [{"a", "b", "c"}, {"d", "e", "f"}]


@pytest.mark.parametrize("seed", range(5))
def test_karate_modularity_and_connectivity(seed):
    adj = karate()
    part = leiden(adj, seed=seed)
    assert modularity(adj, part) > 0.40
    assert all(is_connected(adj, sorted(g)) for g in groups(part))
    assert modularity(adj, louvain(adj, seed=seed)) > 0.38


def test_planted_partition_recovered():
    adj = {}
    blocks = [[f"{b}{i}" for i in range(8)] for b in "xyz"]
    for block in blocks:
        for i, a in enumerate(block):
            for b in block[i + 1 :]:
                adj.setdefault(a, {})[b] = 1.0
    adj["x0"]["y0"] = adj["y0"]["z0"] = 1.0  # one bridge between neighbours
    assert groups(leiden(adj)) == [set(b) for b in blocks]


def test_resolution_limit_and_higher_resolution():
    adj = ring_of_cliques()
    assert len(set(leiden(adj, resolution=1.0).values())) < 30  # cliques get merged
    part = leiden(adj, resolution=2.0)
    assert len(set(part.values())) == 30
    assert all(len({part[(i, j)] for j in range(5)}) == 1 for i in range(30))


def test_hierarchy_respects_max_cluster_size():
    adj = karate()
    tree = hierarchical_leiden(adj, max_cluster_size=10)
    by_id = {c.id: c for c in tree}
    roots = [c for c in tree if c.parent is None]
    assert sorted(n for c in roots for n in c.nodes) == list(range(1, 35))
    for c in tree:
        if c.children:
            kids = sorted(n for k in c.children for n in by_id[k].nodes)
            assert kids == sorted(c.nodes)
            assert all(by_id[k].level == c.level + 1 for k in c.children)
        else:
            assert len(c.nodes) <= 10 or c.level == 3
    assert any(c.level == 1 for c in tree)
    assert all(len(v) >= 1 for v in communities_by_node(tree).values())


EXTRACTION_REPLY = (
    '("entity"<|>Halden Logistics<|>organization<|>A freight company)##'
    '("entity"<|>Mira Okafor<|>person<|>Head of platform at Halden)##'
    '("entity"<|>Paris<|>city<|>Not in the schema)##'
    '("relationship"<|>Mira Okafor<|>Halden Logistics<|>Works at<|>9)##'
    '("relationship"<|>Mira Okafor<|>Paris<|>Visited<|>3)##'
    '("relationship"<|>Mira Okafor<|>Mira Okafor<|>Self<|>5)<|COMPLETE|>'
)


def test_parse_extraction_enforces_schema():
    entities, relations = parse_extraction(EXTRACTION_REPLY, "c1")
    assert set(entities) == {"HALDEN LOGISTICS", "MIRA OKAFOR"}
    assert len(relations) == 1 and relations[0].weight == 9.0
    assert entities["MIRA OKAFOR"].source_ids == {"c1"}
    assert "ORGANIZATION" in build_extraction_prompt("text")


def test_gleaning_counts_calls_and_adds_entities():
    replies = iter(
        [
            EXTRACTION_REPLY,
            '("entity"<|>Ostrava Depot<|>geo<|>A depot)##'
            '("relationship"<|>Halden Logistics<|>Ostrava Depot<|>Runs<|>7)',
            "Y",
            '("entity"<|>Q3 Outage<|>event<|>An outage)',
        ]
    )
    entities, relations, calls = extract_with_gleaning(
        "text", "c1", lambda p: next(replies), max_gleanings=2
    )
    assert calls == 4
    assert {"OSTRAVA DEPOT", "Q3 OUTAGE"} <= set(entities)
    assert len(relations) == 2


def test_gleaning_stops_on_no():
    replies = iter([EXTRACTION_REPLY, "", "N"])
    _, _, calls = extract_with_gleaning(
        "text", "c1", lambda p: next(replies), max_gleanings=3
    )
    assert calls == 3


def entity(name, etype, chunks, desc="d"):
    return Entity(name, etype, [desc], set(chunks))


def test_entity_resolution_merges_and_queues():
    ents = {
        "HALDEN LOGISTICS": entity("HALDEN LOGISTICS", "ORGANIZATION", ["c1", "c2"]),
        "HALDEN LOGISTICS LTD": entity("HALDEN LOGISTICS LTD", "ORGANIZATION", ["c3"]),
        "HALDEN LOGISTIC": entity("HALDEN LOGISTIC", "ORGANIZATION", ["c4"]),
        "HALDEN": entity("HALDEN", "GEO", ["c5"]),
        "HALDEN FREIGHT": entity("HALDEN FREIGHT", "ORGANIZATION", ["c6"]),
        "HALDEN LOGISTICS GROUP": entity("HALDEN LOGISTICS GROUP", "ORGANIZATION", ["c7"]),
    }
    assert normalize_name("Halden Logistics, Ltd.") == "HALDEN LOGISTICS"
    result = resolve_entities(ents)
    assert result.mapping["HALDEN LOGISTICS LTD"] == "HALDEN LOGISTICS"
    assert result.mapping["HALDEN LOGISTIC"] == "HALDEN LOGISTICS"
    assert result.mapping["HALDEN"] == "HALDEN"  # other type: never merged
    assert result.mapping["HALDEN FREIGHT"] == "HALDEN FREIGHT"  # too different
    assert any("HALDEN LOGISTICS GROUP" in p[:2] for p in result.review_pairs)
    rels = [
        Relation("HALDEN LOGISTICS LTD", "HALDEN LOGISTICS", "same", 1.0, {"c3"}),
        Relation("HALDEN LOGISTIC", "HALDEN", "based in", 2.0, {"c4"}),
    ]
    merged, rewritten = apply_resolution(ents, rels, result.mapping)
    assert merged["HALDEN LOGISTICS"].source_ids == {"c1", "c2", "c3", "c4"}
    assert [(r.source, r.target) for r in rewritten] == [("HALDEN LOGISTICS", "HALDEN")]
    uf = UnionFind()
    uf.union("b", "a")
    assert uf.find("b") == "a"


def test_embedding_confirms_uncertain_band():
    ents = {
        "ACME ROBOTICS": entity("ACME ROBOTICS", "ORGANIZATION", ["c1"], "robots"),
        "ACME ROBOTIX": entity("ACME ROBOTIX", "ORGANIZATION", ["c2"], "robots"),
    }
    result = resolve_entities(
        ents,
        accept=0.99,
        review=0.8,
        embed=lambda text: [1.0, 0.0] if "robot" in text else [0, 1],
    )
    assert len(set(result.mapping.values())) == 1 and not result.review_pairs


def small_graph():
    ents = {
        n: entity(n, "ORGANIZATION", [f"c{i}"], f"{n} desc")
        for i, n in enumerate(["A", "B", "C", "D", "E", "F", "G"])
    }
    rels = [
        Relation("A", "B", "ab", 2, {"c0"}),
        Relation("B", "A", "ba", 3, {"c1"}),
        Relation("B", "C", "bc", 1, {"c1"}),
        Relation("A", "C", "ac", 1, {"c2"}),
        Relation("D", "E", "de", 1, {"c3"}),
        Relation("E", "F", "ef", 1, {"c4"}),
        Relation("D", "F", "df", 1, {"c5"}),
        Relation("C", "D", "cd", 1, {"c2"}),
    ]
    return build_graph(ents, rels)


def test_build_graph_merges_parallel_edges():
    graph = small_graph()
    edge = graph.edges[("A", "B")]
    assert edge.weight == 5 and edge.descriptions == ["ab", "ba"]
    assert edge.source_ids == {"c0", "c1"}
    assert largest_connected_component(graph) == {"A", "B", "C", "D", "E", "F"}
    graph.entities["A"].descriptions.append("A again")
    calls = summarize_descriptions(graph, lambda p: "merged")
    assert calls == 1 and graph.entities["A"].descriptions == ["merged"]


def report_llm(prompt):
    return (
        "```json\n"
        + json.dumps(
            {
                "title": "T",
                "summary": "S",
                "rating": 14,
                "findings": [{"summary": "f", "explanation": "e"}],
            }
        )
        + "\n```"
    )


def test_parse_report_tolerates_fences_and_clamps():
    community = Community(0, 0, ["A"])
    report = parse_report(report_llm(""), community)
    assert report.rating == 10.0 and report.findings[0]["summary"] == "f"
    assert parse_report("not json", community).title == "Community 0"


def test_reports_bottom_up_with_substitution():
    graph = small_graph()
    tree = [
        Community(0, 0, ["A", "B", "C", "D", "E", "F"], None, [1, 2]),
        Community(1, 1, ["A", "B", "C"], 0),
        Community(2, 1, ["D", "E", "F"], 0),
    ]
    order = []

    def llm(prompt):
        order.append(prompt)
        return report_llm(prompt)

    reports = generate_reports(tree, graph, llm, max_tokens=8000)
    assert set(reports) == {0, 1, 2}
    assert "# T" not in order[0] and "# T" not in order[1]  # leaves: raw data
    by_id = {c.id: c for c in tree}
    tight = community_context(tree[0], graph, by_id, reports, max_tokens=20)
    assert "# T" in tight  # children's reports used
    assert report_source_chunks(tree[1], graph) == {"c0", "c1", "c2"}


def test_cost_model_counts():
    assert chunk_count(1200) == 1
    assert chunk_count(1200 + 1100 * 9) == 10
    pilot = PilotStats(
        prompt_tokens=1000,
        output_tokens=500,
        calls_per_chunk=2,
        entities_per_chunk=10,
        merge_fraction=0.2,
        summary_input_tokens=300,
        summary_output_tokens=100,
        nodes_per_community=5,
        report_input_tokens=4000,
        report_output_tokens=1000,
    )
    est = estimate_index_cost(
        1200, pilot, price_in_per_m=1.0, price_out_per_m=4.0, dedup_ratio=0.5
    )
    # 1 chunk: input 2*(1000+1200)+500, output 2*500; 1 summary; 1 community
    assert est["input_tokens"] == pytest.approx(4900 + 300 + 4000)
    assert est["output_tokens"] == pytest.approx(1000 + 100 + 1000)
    assert est["llm_calls"] == pytest.approx(4)
    assert 0 < est["extraction_share"] < 1


def test_incremental_update_plan():
    assert chunk_fingerprint("a  b\nc") == chunk_fingerprint("a b c")
    diff = diff_chunks({"c1": "x", "c2": "y", "c3": "z"}, {"c1": "x", "c2": "Y", "c4": "w"})
    assert diff.to_extract == ["c2", "c4"] and diff.to_retract == ["c2", "c3"]
    graph = small_graph()
    touched = remove_chunk_provenance(graph, {"c4"})
    assert "E" in touched and ("E", "F") not in graph.edges
    assert "E" not in graph.entities or graph.entities["E"].source_ids
    old = [Community(0, 0, ["A", "B", "C"]), Community(1, 0, ["D", "E", "F"])]
    new = [Community(0, 0, ["A", "B", "C"]), Community(1, 0, ["D", "F"])]
    plan = plan_report_refresh(old, new, touched)
    assert plan == {"reuse": [0], "regenerate": [1]}
    tree = [Community(0, 0, ["A", "B"], None, [1]), Community(1, 1, ["A"], 0)]
    assert affected_communities(tree, {"A"}) == {0, 1}
