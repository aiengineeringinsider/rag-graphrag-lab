"""Build concrete models from settings. The only place that knows vendor names."""

from __future__ import annotations

from raglab.core.config import EmbeddingSettings, LLMSettings
from raglab.core.errors import ConfigurationError
from raglab.core.protocols import ChatModel, Embedder
from raglab.providers.anthropic import ANTHROPIC_BASE_URL, AnthropicChat
from raglab.providers.fakes import FakeChatModel, HashEmbedder, extractive_responder
from raglab.providers.local import SentenceTransformerEmbedder
from raglab.providers.openai_compat import (
    OPENAI_BASE_URL,
    OpenAICompatibleChat,
    OpenAICompatibleEmbedder,
)


def _secret(value: object) -> str | None:
    getter = getattr(value, "get_secret_value", None)
    return getter() if callable(getter) else None


def build_chat_model(cfg: LLMSettings) -> ChatModel:
    """Return the configured chat model. Self-hosted servers use ``openai_compatible``."""
    key = _secret(cfg.api_key)
    match cfg.provider:
        case "fake":
            return FakeChatModel(name=cfg.model, responder=extractive_responder)
        case "anthropic":
            if key is None:
                raise ConfigurationError("anthropic needs RAGLAB_LLM__API_KEY")
            return AnthropicChat(
                cfg.model,
                api_key=key,
                base_url=cfg.base_url or ANTHROPIC_BASE_URL,
                timeout_s=cfg.timeout_s,
                max_retries=cfg.max_retries,
            )
        case "openai" | "openai_compatible":
            return OpenAICompatibleChat(
                cfg.model,
                base_url=cfg.base_url or OPENAI_BASE_URL,
                api_key=key,
                timeout_s=cfg.timeout_s,
                max_retries=cfg.max_retries,
                provider=cfg.provider,
            )
    raise ConfigurationError(f"unknown LLM provider {cfg.provider!r}")  # pragma: no cover


def build_embedder(cfg: EmbeddingSettings) -> Embedder:
    """Return the configured embedder with the dimension the index expects."""
    match cfg.provider:
        case "hash":
            return HashEmbedder(dimension=cfg.dimension, name=cfg.model)
        case "sentence_transformers":
            embedder = SentenceTransformerEmbedder(
                cfg.model,
                batch_size=cfg.batch_size,
                query_prefix=cfg.query_prefix,
                document_prefix=cfg.document_prefix,
            )
            if embedder.dimension != cfg.dimension:
                raise ConfigurationError(
                    f"{cfg.model} has dimension {embedder.dimension}, "
                    f"but RAGLAB_EMBEDDING__DIMENSION is {cfg.dimension}"
                )
            return embedder
        case "openai" | "openai_compatible":
            return OpenAICompatibleEmbedder(
                cfg.model,
                cfg.dimension,
                base_url=cfg.base_url or OPENAI_BASE_URL,
                api_key=_secret(cfg.api_key),
                batch_size=cfg.batch_size,
                timeout_s=cfg.timeout_s,
                provider=cfg.provider,
                query_prefix=cfg.query_prefix,
                document_prefix=cfg.document_prefix,
            )
    raise ConfigurationError(f"unknown embedder {cfg.provider!r}")  # pragma: no cover
