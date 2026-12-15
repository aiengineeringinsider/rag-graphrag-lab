"""Production wiring: ``uvicorn raglab.api.main:build_app --factory`` (Chapter 20)."""

from __future__ import annotations

from fastapi import FastAPI

from raglab.api.app import create_app
from raglab.api.service import RAGService
from raglab.core.config import Settings, load_settings
from raglab.core.logging import configure_logging
from raglab.generation.pipeline import RAGPipeline
from raglab.providers.factory import build_chat_model, build_embedder
from raglab.retrieval.dense import DenseRetriever
from raglab.security.auth import TokenVerifier
from raglab.stores.pgvector import PgVectorStore


# region book: ch20-production-wiring-app-factory
def build_app(settings: Settings | None = None) -> FastAPI:
    """Compose the service from settings: the only module that names concrete classes."""
    settings = settings or load_settings()
    configure_logging(json_output=settings.env != "dev")
    llm = build_chat_model(settings.llm)
    embedder = build_embedder(settings.embedding)
    store = PgVectorStore.connect(
        settings.db.url.get_secret_value(),
        index_version=settings.index_version,
        embed_model=embedder.name,
        min_size=settings.db.pool_min,
        max_size=settings.db.pool_max,
    )
    pipeline = RAGPipeline(
        llm, DenseRetriever(embedder, store), min_score=settings.score_floor
    )
    secret = settings.auth.hs256_secret
    verify = TokenVerifier(
        issuer=settings.auth.issuer,
        audience=settings.auth.audience,
        jwks_url=settings.auth.jwks_url,
        hs256_secret=secret.get_secret_value() if secret else None,
    )
    service = RAGService(settings, pipeline, checks={"database": store.ping})
    return create_app(service, verify, on_shutdown=store.close)


# endregion
