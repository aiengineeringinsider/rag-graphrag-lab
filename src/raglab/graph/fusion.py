"""Unified graph and vector fusion: rerank everything together, then budget."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from raglab.context.builder import build_context
from raglab.core.protocols import CrossScorer, Filters, Retriever
from raglab.core.types import Hit
from raglab.graph.local import GraphContext, LocalGraphRetriever
from raglab.rerank.rerankers import rerank


@dataclass(frozen=True, slots=True)
class FusedContext:
    results: list[Hit]
    context: str
    graph_context: GraphContext
    graph_share: float


# region book: ch11-unified-fusion
def triples_to_hits(context: GraphContext) -> list[Hit]:
    """Render graph triples as citable, rerankable natural language.

    A cross-encoder scores "Acme supplies Meridian, per the 2025 master
    agreement" well and "Acme -[SUPPLIES]-> Meridian" badly, because the arrow
    form resembles nothing in its training data.
    """
    hits: list[Hit] = []
    for i, triple in enumerate(context.triples):
        subject, _, remainder = triple.partition(" -[")
        rel_type, _, obj = remainder.partition("]-> ")
        sentence = f"{subject} {rel_type.lower().replace('_', ' ')} {obj}."
        if i < len(context.evidence):
            sentence += f' Supporting text: "{context.evidence[i]}"'
        source = context.source_uris[i] if i < len(context.source_uris) else "graph"
        hits.append(
            Hit(
                id=f"graph:{i}",
                text=sentence,
                score=0.0,
                doc_id=source,
                metadata={"origin": "graph", "triple": triple, "source_uri": source},
            )
        )
    return hits


class HybridGraphRAG:
    """Fuse graph and vector evidence into one ranked, budgeted context."""

    def __init__(
        self,
        vectors: Retriever,
        graph: LocalGraphRetriever,
        scorer: CrossScorer,
        *,
        token_budget: int = 2600,
        graph_boost: float = 1.10,
    ) -> None:
        self.vectors, self.graph, self.scorer = vectors, graph, scorer
        self.token_budget = token_budget
        # Small on purpose: graph sentences are short and under-score against
        # long passages on rerankers trained mostly on passage ranking.
        self.graph_boost = graph_boost
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="graphrag")

    def retrieve(self, question: str, tenant_id: str, top_k: int = 6) -> FusedContext:
        filters: Filters = {"tenant_id": tenant_id}
        vec_future = self._pool.submit(self.vectors.retrieve, question, top_k * 4, filters)
        graph_context = self._pool.submit(self.graph.retrieve, question, tenant_id).result()
        pooled = vec_future.result()
        # Graph-guided expansion: also fetch passages about entities found by
        # traversal that the question never named.
        discovered = [
            e for e in graph_context.seed_entities if e.lower() not in question.lower()
        ]
        if discovered:
            expanded = f"{question} {' '.join(discovered[:5])}"
            pooled += self.vectors.retrieve(expanded, top_k * 2, filters)
        pooled += triples_to_hits(graph_context)
        ranked = sorted(
            (
                self._boost(h)
                for h in rerank(question, pooled, self.scorer, top_n=len(pooled))
            ),
            key=lambda h: h.get("score", 0.0),
            reverse=True,
        )
        context, admitted = build_context(ranked, token_budget=self.token_budget)
        from_graph = sum(h.get("metadata", {}).get("origin") == "graph" for h in admitted)
        return FusedContext(
            admitted, context, graph_context, from_graph / max(1, len(admitted))
        )

    def _boost(self, hit: Hit) -> Hit:
        if hit.get("metadata", {}).get("origin") != "graph":
            return hit
        return Hit(**{**hit, "score": hit.get("score", 0.0) * self.graph_boost})


# endregion
