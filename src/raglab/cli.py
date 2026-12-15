"""Command line entry point: ``raglab ingest | ask | eval | serve``.

Every command reads the same ``RAGLAB_*`` settings as the API, so a question
asked here goes through exactly the pipeline the service runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from raglab.core.config import Settings, load_settings
from raglab.core.logging import configure_logging
from raglab.core.optional import optional_import, require
from raglab.core.protocols import Embedder, VectorStore
from raglab.evaluation.dataset import GoldenCase
from raglab.evaluation.ranking import mean_defined, recall_at_k, reciprocal_rank
from raglab.evaluation.runner import doc_ids, relevant_docs
from raglab.generation.pipeline import RAGPipeline
from raglab.ingestion.indexer import index_paths
from raglab.providers.factory import build_chat_model, build_embedder
from raglab.retrieval.dense import DenseRetriever
from raglab.stores.memory import InMemoryVectorStore
from raglab.stores.pgvector import PgVectorStore

uvicorn = optional_import("uvicorn")

DEFAULT_TENANT = "default"
DEFAULT_GROUP = "everyone"


def _store(settings: Settings, embedder: Embedder, corpus: Path | None) -> VectorStore:
    """An in-memory index over ``corpus`` when given, otherwise the configured Postgres."""
    if corpus is not None:
        store = InMemoryVectorStore(embedder.dimension)
        index_paths(
            [corpus], embedder, store, tenant_id=DEFAULT_TENANT, acl_groups=[DEFAULT_GROUP]
        )
        return store
    return PgVectorStore.connect(
        settings.db.url.get_secret_value(),
        index_version=settings.index_version,
        embed_model=embedder.name,
    )


def _scope(args: argparse.Namespace) -> dict[str, object]:
    return {"tenant_id": args.tenant, "acl_groups": args.groups}


def cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    embedder = build_embedder(settings.embedding)
    store = _store(settings, embedder, corpus=None)
    count = index_paths(
        args.paths, embedder, store, tenant_id=args.tenant, acl_groups=args.groups
    )
    print(f"indexed {count} chunks")
    return 0


def cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    embedder = build_embedder(settings.embedding)
    retriever = DenseRetriever(embedder, _store(settings, embedder, args.corpus))
    pipeline = RAGPipeline(
        build_chat_model(settings.llm), retriever, min_score=settings.score_floor
    )
    result = pipeline.query(args.question, filters=_scope(args), top_k=settings.top_k)
    print(result.answer)
    for i, hit in enumerate(result.sources, 1):
        print(f"  [{i}] {hit['id']}  score={hit.get('score', 0.0):.3f}")
    return 0


def evaluate_retrieval(
    cases: Sequence[GoldenCase], retriever: DenseRetriever, scope: dict[str, object], k: int
) -> dict[str, float]:
    """Document-level recall@k and MRR over the answerable cases."""
    recalls: list[float | None] = []
    ranks: list[float] = []
    for case in cases:
        if not case.answerable:
            continue
        docs = doc_ids(retriever.retrieve(case.question, k, scope))
        relevant = relevant_docs(case)
        recalls.append(recall_at_k(docs, relevant, k))
        ranks.append(reciprocal_rank(docs, relevant))
    return {"recall_at_k": mean_defined(recalls), "mrr": sum(ranks) / max(1, len(ranks))}


def cmd_eval(args: argparse.Namespace, settings: Settings) -> int:
    lines = args.golden.read_text(encoding="utf-8").splitlines()
    cases = [GoldenCase(**json.loads(line)) for line in lines if line.strip()]
    embedder = build_embedder(settings.embedding)
    retriever = DenseRetriever(embedder, _store(settings, embedder, args.corpus))
    scores = evaluate_retrieval(cases, retriever, _scope(args), settings.top_k)
    print(json.dumps(scores, indent=2))
    failures = [
        name
        for name, value, floor in (
            ("recall_at_k", scores["recall_at_k"], args.min_recall),
            ("mrr", scores["mrr"], args.min_mrr),
        )
        if value < floor
    ]
    if failures:
        print(f"quality gate failed: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0


def cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    server = require(uvicorn, "uvicorn", "api")
    server.run("raglab.api.main:build_app", factory=True, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="raglab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def scoped(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("--tenant", default=DEFAULT_TENANT)
        p.add_argument("--groups", nargs="+", default=[DEFAULT_GROUP])
        return p

    ingest = scoped(sub.add_parser("ingest", help="index files into Postgres"))
    ingest.add_argument("paths", nargs="+", type=Path)
    ingest.set_defaults(handler=cmd_ingest)

    ask = scoped(sub.add_parser("ask", help="answer one question"))
    ask.add_argument("question")
    ask.add_argument("--corpus", type=Path, help="index this folder in memory instead")
    ask.set_defaults(handler=cmd_ask)

    ev = scoped(sub.add_parser("eval", help="score retrieval on a golden set"))
    ev.add_argument("golden", type=Path, help="JSON lines of GoldenCase fields")
    ev.add_argument("--corpus", type=Path)
    ev.add_argument("--min-recall", type=float, default=0.0)
    ev.add_argument("--min-mrr", type=float, default=0.0)
    ev.set_defaults(handler=cmd_eval)

    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(handler=cmd_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings()
    configure_logging(json_output=settings.env != "dev")
    code: int = args.handler(args, settings)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
