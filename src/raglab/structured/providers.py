"""Provider-native structured output through the ``ChatModel`` protocol (Chapter 14).

Both adapters in ``raglab.providers`` honour ``json_schema``: OpenAI-compatible
servers (OpenAI, vLLM guided decoding, Ollama) through ``response_format``, and
Anthropic through a forced tool call. Callers never touch a vendor SDK.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel

from raglab.core.errors import ProviderError, ValidationFailedError
from raglab.core.protocols import ChatModel
from raglab.core.types import Message
from raglab.structured.parsing import parse_output
from raglab.structured.schemas import export_schema, schema_name

logger = logging.getLogger(__name__)
M = TypeVar("M", bound=BaseModel)


# region book: ch14-guided-json
def guided_json(llm: ChatModel, prompt: str, schema: dict[str, Any]) -> str:
    """Constrained decoding: the server only emits tokens that keep the JSON valid.

    With a self-hosted vLLM server behind ``OpenAICompatibleChat`` this becomes
    guided decoding; hosted providers apply their own strict mode.
    """
    messages = [Message(role="user", content=prompt)]
    return llm.complete(messages, temperature=0.0, json_schema=schema).text


# endregion


# region book: ch14-same-pydantic-model-response
def response_format(model: type[BaseModel]) -> dict[str, Any]:
    """OpenAI-compatible chat response_format for strict structured output."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_name(model),
            "strict": True,
            "schema": export_schema(model),
        },
    }


def tool_definition(model: type[BaseModel], description: str) -> dict[str, Any]:
    """A tool whose input schema is the model; the model decides whether to call it."""
    return {
        "name": schema_name(model),
        "description": description,
        "input_schema": export_schema(model),
    }


# endregion


# region book: ch14-adapters-that-return-validated
def native_structured(llm: ChatModel, prompt: str, schema: type[M]) -> M:
    """Ask the provider for schema-constrained JSON, then validate it locally anyway."""
    json_schema = {**export_schema(schema), "title": schema_name(schema)}
    raw = guided_json(llm, prompt, json_schema)
    result = parse_output(raw, schema)
    if result.value is None:
        raise ValidationFailedError("; ".join(result.errors))
    return result.value


def native_or_fallback(native: Callable[[], M], fallback: Callable[[], M]) -> M:
    """Prefer the provider's native mode; on a provider error use prompt-and-validate."""
    try:
        return native()
    except (ProviderError, ValidationFailedError) as exc:
        logger.warning("structured.native_failed", extra={"error": str(exc)})
        return fallback()


# endregion
