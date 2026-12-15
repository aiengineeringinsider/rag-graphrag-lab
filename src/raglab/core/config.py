"""Typed settings read from the environment (twelve-factor).

Every variable starts with ``RAGLAB_``; nested groups use a double underscore,
for example ``RAGLAB_LLM__PROVIDER=anthropic`` or ``RAGLAB_DB__URL=...``.
Secrets are ``SecretStr`` so they never appear in logs or reprs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from raglab.core.errors import ConfigurationError

MODEL_SCORE_FLOOR = 0.35
HASH_SCORE_FLOOR = 0.25

LLMProvider = Literal["openai", "anthropic", "openai_compatible", "fake"]
EmbeddingProvider = Literal["openai", "openai_compatible", "sentence_transformers", "hash"]


class LLMSettings(BaseModel):
    """Which chat model to call. ``openai_compatible`` covers vLLM, Ollama, LM Studio."""

    provider: LLMProvider = "fake"
    model: str = "fake-chat"
    base_url: str | None = None
    api_key: SecretStr | None = None
    timeout_s: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    fallback_model: str | None = None

    @model_validator(mode="after")
    def _check_credentials(self) -> LLMSettings:
        needs_key = self.provider in {"openai", "anthropic"}
        if needs_key and self.api_key is None:
            raise ValueError(f"RAGLAB_LLM__API_KEY is required for {self.provider}")
        if self.provider == "openai_compatible" and not self.base_url:
            raise ValueError("RAGLAB_LLM__BASE_URL is required for openai_compatible")
        return self


class EmbeddingSettings(BaseModel):
    """Which embedding model to call, and the dimension the index was built with."""

    provider: EmbeddingProvider = "hash"
    model: str = "hash-384"
    base_url: str | None = None
    api_key: SecretStr | None = None
    dimension: int = Field(default=384, gt=0)
    batch_size: int = Field(default=64, gt=0)
    timeout_s: float = Field(default=30.0, gt=0)
    # Asymmetric models expect these (e.g. "search_query: "); see Chapter 5.
    query_prefix: str = ""
    document_prefix: str = ""


class DatabaseSettings(BaseModel):
    url: SecretStr = SecretStr("postgresql://raglab:raglab@localhost:5432/raglab")
    pool_min: int = 1
    pool_max: int = 10


class GraphSettings(BaseModel):
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: SecretStr = SecretStr("neo4jpass")


class AuthSettings(BaseModel):
    issuer: str = "https://auth.example.com/"
    audience: str = "raglab-api"
    jwks_url: str | None = None
    hs256_secret: SecretStr | None = None


# region book: ch20-settings
class Settings(BaseSettings):
    """Twelve-factor configuration: every setting comes from the environment."""

    model_config = SettingsConfigDict(
        env_prefix="RAGLAB_", env_nested_delimiter="__", env_file=".env", extra="ignore"
    )

    env: Literal["dev", "test", "staging", "prod"] = "dev"
    top_k: int = Field(default=6, ge=1, le=50)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)  # calibrate (Ch 9)
    request_timeout_s: float = Field(default=20.0, gt=0)
    index_version: str = "v1"
    redis_url: str = "redis://localhost:6379/0"
    llm: LLMSettings = LLMSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    db: DatabaseSettings = DatabaseSettings()
    graph: GraphSettings = GraphSettings()
    auth: AuthSettings = AuthSettings()

    @model_validator(mode="after")
    def _no_fakes_in_prod(self) -> Settings:
        offline = self.llm.provider == "fake" or self.embedding.provider == "hash"
        if self.env == "prod" and offline:
            raise ValueError("fake and hash providers are not allowed when RAGLAB_ENV=prod")
        return self

    @property
    def score_floor(self) -> float:
        """The abstention floor: RAGLAB_MIN_SCORE, or a default for the embedder.

        Hash embeddings are not semantic, so their cosines sit far lower than a real
        model's; the offline default keeps the fakes usable without hiding the knob.
        """
        if self.min_score is not None:
            return self.min_score
        return HASH_SCORE_FLOOR if self.embedding.provider == "hash" else MODEL_SCORE_FLOOR


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Read settings once at startup and fail fast with a readable message."""
    try:
        if environ is None:
            return Settings()
        return Settings.model_validate(_nest(environ), strict=False)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc


# endregion


def _nest(environ: Mapping[str, str]) -> dict[str, object]:
    """Turn ``RAGLAB_A__B=v`` pairs into ``{"a": {"b": "v"}}`` for explicit mappings."""
    nested: dict[str, object] = {}
    for key, value in environ.items():
        if not key.startswith("RAGLAB_"):
            continue
        parts = key.removeprefix("RAGLAB_").lower().split("__")
        node = nested
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ConfigurationError(f"{key} conflicts with a scalar setting")
            node = child
        node[parts[-1]] = value
    return nested
