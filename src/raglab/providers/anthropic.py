"""Chat adapter for the Anthropic Messages API, without the vendor SDK.

System messages are lifted into the top-level ``system`` field, as the API
requires. Structured output uses a forced tool call whose input schema is the
requested JSON schema, which the API validates before returning.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from typing import Any, Unpack

import httpx

from raglab.core.retry import retry_call
from raglab.core.types import Completion, Message, SamplingParams, Usage
from raglab.providers.http import iter_sse_data, post_json, raise_for_provider

ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 1024
STRUCTURED_TOOL = "emit_output"


def _messages_body(
    model: str, messages: Sequence[Message], params: SamplingParams, *, stream: bool
) -> dict[str, Any]:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m["role"] != "system"
    ]
    body: dict[str, Any] = {
        "model": model,
        "messages": turns,
        "stream": stream,
        "max_tokens": params.get("max_tokens", DEFAULT_MAX_TOKENS),
    }
    if system:
        body["system"] = system
    for key in ("temperature", "top_p"):
        if key in params:
            body[key] = params[key]
    if "stop" in params:
        body["stop_sequences"] = params["stop"]
    schema = params.get("json_schema")
    if schema is not None:
        body["tools"] = [
            {
                "name": STRUCTURED_TOOL,
                "input_schema": schema,
                "description": "Return the answer in this exact structure.",
            }
        ]
        body["tool_choice"] = {"type": "tool", "name": STRUCTURED_TOOL}
    return body


def _text_of(content: list[dict[str, Any]]) -> str:
    """Concatenate text blocks, or serialise the forced tool call's input."""
    for block in content:
        if block.get("type") == "tool_use" and block.get("name") == STRUCTURED_TOOL:
            return json.dumps(block.get("input", {}))
    return "".join(b.get("text", "") for b in content if b.get("type") == "text")


class AnthropicChat:
    """``ChatModel`` over ``POST {base_url}/messages``."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = ANTHROPIC_BASE_URL,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = model
        self._url = base_url.rstrip("/") + "/messages"
        self._retries = max_retries
        self._client = client or httpx.Client(timeout=timeout_s)
        self._headers = {"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION}

    def complete(
        self, messages: Sequence[Message], **params: Unpack[SamplingParams]
    ) -> Completion:
        body = _messages_body(self.name, messages, params, stream=False)
        payload = retry_call(
            lambda: post_json(
                self._client, self._url, body, provider="anthropic", headers=self._headers
            ),
            attempts=self._retries + 1,
        )
        usage = payload.get("usage") or {}
        return Completion(
            text=_text_of(payload.get("content", [])),
            model=payload.get("model", self.name),
            usage=Usage(usage.get("input_tokens", 0), usage.get("output_tokens", 0)),
            finish_reason=payload.get("stop_reason"),
        )

    def stream(
        self, messages: Sequence[Message], **params: Unpack[SamplingParams]
    ) -> Iterator[str]:
        body = _messages_body(self.name, messages, params, stream=True)
        with self._client.stream(
            "POST", self._url, json=body, headers=self._headers
        ) as response:
            if not response.is_success:
                response.read()
                raise_for_provider(response, "anthropic")
            for event in iter_sse_data(response.iter_lines()):
                if event.get("type") != "content_block_delta":
                    continue
                delta = event.get("delta", {})
                text = delta.get("text") or delta.get("partial_json")
                if text:
                    yield text

    def close(self) -> None:
        self._client.close()
