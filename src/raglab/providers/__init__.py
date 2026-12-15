"""Model adapters behind the core protocols. Import vendors only through the factory."""

from raglab.providers.anthropic import AnthropicChat
from raglab.providers.factory import build_chat_model, build_embedder
from raglab.providers.fakes import FakeChatModel, HashEmbedder
from raglab.providers.openai_compat import OpenAICompatibleChat, OpenAICompatibleEmbedder

__all__ = [
    "AnthropicChat",
    "FakeChatModel",
    "HashEmbedder",
    "OpenAICompatibleChat",
    "OpenAICompatibleEmbedder",
    "build_chat_model",
    "build_embedder",
]
