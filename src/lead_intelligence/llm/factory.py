from __future__ import annotations

import os

from .adapters import MockAdapter, OllamaAdapter, OpenAICompatibleAdapter
from .base import LLMAdapter, LLMError


def create_llm(provider: str) -> LLMAdapter | None:
    """Create a provider adapter. Pipeline code does not know provider-specific details."""
    if provider == "none":
        return None
    if provider == "mock":
        return MockAdapter()
    if provider == "ollama":
        return OllamaAdapter(
            model=os.environ.get("OLLAMA_MODEL", "gemma4:e2b"),
            base_url=os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat"),
        )
    if provider == "api":
        return OpenAICompatibleAdapter.from_env()
    raise LLMError(f"Unknown LLM provider: {provider}")
