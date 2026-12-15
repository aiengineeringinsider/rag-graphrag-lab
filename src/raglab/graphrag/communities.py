"""Community detection: modularity, Louvain, Leiden, and the community hierarchy.

Pure Python, so the unit tests run anywhere. For graphs above a few hundred thousand
edges, use graspologic, igraph with leidenalg, or Neo4j Graph Data Science instead.
"""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Generic, TypeVar

N = TypeVar("N", bound=Hashable)
Adjacency = Mapping[N, Mapping[N, float]]
EPS = 1e-12


@dataclass
class _Graph:
    """Integer-indexed undirected graph. A self-loop holds weight inside a node."""

    nbrs: list[dict[int, float]]
    loops: list[float]

    @property
    def n(self) -> int:
        return len(self.nbrs)

    def strength(self, v: int) -> float:
        return sum(self.nbrs[v].values()) + 2.0 * self.loops[v]


def _to_graph(adj: Adjacency[N]) -> tuple[_Graph, list[N]]:
    """Index the nodes. One direction of each edge is enough; weights are symmetric."""
    names: set[N] = set(adj)
    for row in adj.values():
        names.update(row)
    nodes = sorted(names, key=str)
    index = {name: i for i, name in enumerate(nodes)}
    g = _Graph([{} for _ in nodes], [0.0] * len(nodes))
    for a, row in adj.items():
        for b, w in row.items():
            i, j = index[a], index[b]
            if i == j:
                g.loops[i] = float(w)
            else:
                g.nbrs[i][j] = g.nbrs[j][i] = float(w)
    return g, nodes


# region book: ch21-modularity
def modularity(
    adj: Adjacency[N], partition: Mapping[N, int], resolution: float = 1.0
) -> float:
    """Q = sum over communities of L_c/m - resolution * (K_c / 2m) ** 2."""
    g, nodes = _to_graph(adj)
    strength = [g.strength(v) for v in range(g.n)]
    m = sum(strength) / 2.0
    if m == 0:
        return 0.0
    inside: dict[int, float] = {}
    total: dict[int, float] = {}
    for v in range(g.n):
        c = partition[nodes[v]]
        total[c] = total.get(c, 0.0) + strength[v]
        inside[c] = inside.get(c, 0.0) + g.loops[v]
        for u, w in g.nbrs[v].items():
            if u > v and partition[nodes[u]] == c:
                inside[c] += w
    return sum(inside[c] / m - resolution * (total[c] / (2 * m)) ** 2 for c in total)


# endregion


class _State:
    """A partition of one graph level, with the totals local moving needs."""

    def __init__(self, g: _Graph, comm: list[int], resolution: float) -> None:
        self.g, self.comm, self.res = g, comm, resolution
        self.k = [g.strength(v) for v in range(g.n)]
        self.m2 = sum(self.k)  # 2m
        self.tot = [0.0] * g.n
        self.size = [0] * g.n
        for v, c in enumerate(comm):
            self.tot[c] += self.k[v]
            self.size[c] += 1
        self.free = {c for c in range(g.n) if self.size[c] == 0}

    # region book: ch21-local-move
    def move(self, v: int) -> bool:
        """Move v to the community with the largest modularity gain."""
        g, comm, k = self.g, self.comm, self.k
        weights: dict[int, float] = {}
        for u, w in g.nbrs[v].items():
            weights[comm[u]] = weights.get(comm[u], 0.0) + w
        current = comm[v]
        self.tot[current] -= k[v]
        self.size[current] -= 1
        if self.size[current] == 0:
            self.free.add(current)
        best = current
        stay = weights.get(current, 0.0)
        best_gain = stay - self.res * k[v] * self.tot[current] / self.m2
        for c, w in weights.items():
            gain = w - self.res * k[v] * self.tot[c] / self.m2
            if gain > best_gain + EPS:
                best, best_gain = c, gain
        if best_gain < -EPS:  # standing alone beats every option
            best = min(self.free)
        comm[v] = best
        self.tot[best] += k[v]
        self.size[best] += 1
        self.free.discard(best)
        return best != current

    # endregion

    def fast_local_move(self, order: list[int]) -> None:
        """Leiden's queue: after a move, revisit only neighbours outside the new home."""
        queue = deque(order)
        queued = [True] * self.g.n
        while queue:
            v = queue.popleft()
            queued[v] = False
            if self.move(v):
                for u in self.g.nbrs[v]:
                    if self.comm[u] != self.comm[v] and not queued[u]:
                        queue.append(u)
                        queued[u] = True


def _aggregate(g: _Graph, comm: list[int]) -> tuple[_Graph, list[int]]:
    """Collapse each community into one node; internal weight becomes a self-loop."""
    index: dict[int, int] = {}
    for c in comm:
        index.setdefault(c, len(index))
    agg = _Graph([{} for _ in index], [0.0] * len(index))
    for v in range(g.n):
        cv = index[comm[v]]
        agg.loops[cv] += g.loops[v]
        for u, w in g.nbrs[v].items():
            if u <= v:
                continue
            cu = index[comm[u]]
            if cu == cv:
                agg.loops[cv] += w
            else:
                agg.nbrs[cv][cu] = agg.nbrs[cv].get(cu, 0.0) + w
                agg.nbrs[cu][cv] = agg.nbrs[cv][cu]
    return agg, [index[comm[v]] for v in range(g.n)]


def _lift(members: list[list[int]], mapping: list[int], size: int) -> list[list[int]]:
    """Carry the original nodes inside each node up to the aggregate graph."""
    lifted: list[list[int]] = [[] for _ in range(size)]
    for v, c in enumerate(mapping):
        lifted[c].extend(members[v])
    return lifted


def _result(members: list[list[int]], comm: list[int], nodes: list[N]) -> dict[N, int]:
    index: dict[int, int] = {}
    out: dict[N, int] = {}
    for v, c in enumerate(comm):
        cid = index.setdefault(c, len(index))
        for original in members[v]:
            out[nodes[original]] = cid
    return out


# region book: ch21-louvain
def louvain(adj: Adjacency[N], resolution: float = 1.0, seed: int = 0) -> dict[N, int]:
    """Blondel et al. (2008): sweep local moves to a fixed point, aggregate, repeat."""
    g, nodes = _to_graph(adj)
    rng = random.Random(seed)
    members = [[v] for v in range(g.n)]
    while True:
        state = _State(g, list(range(g.n)), resolution)
        if state.m2 == 0:
            break
        order, improved = list(range(g.n)), False
        while True:
            rng.shuffle(order)
            if not sum(state.move(v) for v in order):
                break
            improved = True
        if not improved:
            break
        g, mapping = _aggregate(g, state.comm)
        members = _lift(members, mapping, g.n)
    return _result(members, list(range(g.n)), nodes)


# endregion


# region book: ch21-refine
def _well_connected(ext: float, size: float, total: float, res: float, m2: float) -> bool:
    """Traag et al.'s test: enough weight to the rest of the community S."""
    return ext >= res * size * (total - size) / m2


def _refine(state: _State, theta: float, rng: random.Random) -> list[int]:
    """Split each community into well-connected parts (Traag et al., 2019)."""
    g, k, m2, res = state.g, state.k, state.m2, state.res
    refined = list(range(g.n))
    total = k[:]  # K of each refined community
    groups: dict[int, list[int]] = {}
    for v, c in enumerate(state.comm):
        groups.setdefault(c, []).append(v)
    for nodes in groups.values():
        if len(nodes) == 1:
            continue
        inside = set(nodes)
        k_s = sum(k[v] for v in nodes)
        ext = {v: sum(w for u, w in g.nbrs[v].items() if u in inside) for v in nodes}
        alone = dict.fromkeys(nodes, True)
        order = nodes[:]
        rng.shuffle(order)
        for v in order:
            if not alone[v] or not _well_connected(ext[v], k[v], k_s, res, m2):
                continue  # v is not well connected to S
            links: dict[int, float] = {}
            for u, w in g.nbrs[v].items():
                if u in inside:
                    links[refined[u]] = links.get(refined[u], 0.0) + w
            options = [(v, 0.0)]  # staying alone is always allowed
            for c, w in links.items():
                if not _well_connected(ext[c], total[c], k_s, res, m2):
                    continue  # c is not well connected to S
                gain = w - res * k[v] * total[c] / m2
                if gain >= 0:
                    options.append((c, gain))
            best = max(gain for _, gain in options)
            odds = [math.exp((gain - best) / theta) for _, gain in options]
            chosen = rng.choices([c for c, _ in options], weights=odds)[0]
            if chosen == v:
                continue
            ext[chosen] += ext[v] - 2.0 * links[chosen]
            total[chosen] += k[v]
            refined[v] = chosen
            alone[v] = alone[chosen] = False
    return refined


# endregion


# region book: ch21-leiden
def leiden(
    adj: Adjacency[N], resolution: float = 1.0, seed: int = 0, theta: float = 0.01
) -> dict[N, int]:
    """Fast local moving, refinement, then aggregation on the refined partition."""
    g, nodes = _to_graph(adj)
    rng = random.Random(seed)
    members = [[v] for v in range(g.n)]
    comm = list(range(g.n))
    while True:
        state = _State(g, comm, resolution)
        if state.m2 == 0:
            break
        order = list(range(g.n))
        rng.shuffle(order)
        state.fast_local_move(order)
        comm = state.comm
        if len(set(comm)) == g.n:  # every node alone: converged
            break
        refined = _refine(state, theta, rng)
        if len(set(refined)) == g.n:  # nothing merged: aggregate as Louvain
            refined = comm
        agg, mapping = _aggregate(g, refined)
        start = {mapping[v]: comm[v] for v in range(g.n)}  # start from unrefined
        index: dict[int, int] = {}
        comm = [index.setdefault(start[c], len(index)) for c in range(agg.n)]
        members = _lift(members, mapping, agg.n)
        g = agg
    return _result(members, comm, nodes)


# endregion


# region book: ch21-hierarchy
@dataclass
class Community(Generic[N]):
    """One node of the community hierarchy. Level 0 is the coarsest."""

    id: int
    level: int
    nodes: list[N]
    parent: int | None = None
    children: list[int] = field(default_factory=list)


def _groups(partition: Mapping[N, int]) -> list[list[N]]:
    groups: dict[int, list[N]] = {}
    for node, c in partition.items():
        groups.setdefault(c, []).append(node)
    return sorted((sorted(g, key=str) for g in groups.values()), key=lambda g: str(g[0]))


def induced_subgraph(adj: Adjacency[N], nodes: Sequence[N]) -> dict[N, dict[N, float]]:
    keep = set(nodes)
    return {a: {b: w for b, w in adj.get(a, {}).items() if b in keep} for a in keep}


def hierarchical_leiden(
    adj: Adjacency[N],
    *,
    max_cluster_size: int = 10,
    resolution: float = 1.0,
    seed: int = 0,
    max_levels: int = 4,
) -> list[Community[N]]:
    """Re-run Leiden inside every community larger than ``max_cluster_size``."""
    out: list[Community[N]] = []

    def add(level: int, nodes: list[N], parent: int | None) -> Community[N]:
        community = Community(len(out), level, nodes, parent)
        out.append(community)
        if parent is not None:
            out[parent].children.append(community.id)
        return community

    queue = deque(add(0, group, None) for group in _groups(leiden(adj, resolution, seed)))
    while queue:
        community = queue.popleft()
        if len(community.nodes) <= max_cluster_size or community.level + 1 >= max_levels:
            continue
        sub = induced_subgraph(adj, community.nodes)
        split = _groups(leiden(sub, resolution, seed))
        if len(split) < 2:
            continue  # cannot be split: stays a leaf
        for group in split:
            queue.append(add(community.level + 1, group, community.id))
    return out


# endregion


def is_connected(adj: Adjacency[N], nodes: Sequence[N]) -> bool:
    """True when the nodes induce a connected subgraph (Leiden guarantees this)."""
    if not nodes:
        return True
    sub = induced_subgraph(adj, nodes)
    for a, row in list(sub.items()):
        for b, w in row.items():
            sub.setdefault(b, {})[a] = w
    seen, stack = {nodes[0]}, [nodes[0]]
    while stack:
        for b in sub.get(stack.pop(), {}):
            if b not in seen:
                seen.add(b)
                stack.append(b)
    return len(seen) == len(set(nodes))


def communities_by_node(communities: Sequence[Community[N]]) -> dict[N, list[int]]:
    """Every community a node belongs to, coarsest level first."""
    out: dict[N, list[int]] = {}
    for community in sorted(communities, key=lambda c: (c.level, c.id)):
        for node in community.nodes:
            out.setdefault(node, []).append(community.id)
    return out
