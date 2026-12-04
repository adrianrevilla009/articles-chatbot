"""Build a provider from a spec string ``<provider>:<model>``.

    mock | mock:small | mock:big | mock:fail
    ollama:qwen2.5:7b            (OLLAMA_URL, default http://host.docker.internal:11434)
    anthropic:claude-opus-5-5    (key from BIG_LLM_API_KEY_ENV, default ANTHROPIC_API_KEY)
    none                         (slot disabled)
"""
from __future__ import annotations

import os

from api.llm.anthropic_llm import AnthropicLLM
from api.llm.mock import MockLLM
from api.llm.ollama import OllamaLLM


def make_llm(spec: str | None):
    """Turn a spec like ``ollama:qwen2.5:7b`` into a provider object; ``none`` or empty disables the
    slot. Only the text before the first colon is the provider, so model names may contain
    colons.
    """
    if not spec or spec == "none":
        return None
    provider, _, model = spec.partition(":")
    if provider == "mock":
        return MockLLM(variant=model or "small", fail=(model == "fail"))
    if provider == "ollama":
        return OllamaLLM(model, os.getenv("OLLAMA_URL", "http://host.docker.internal:11434"),
                         timeout_s=float(os.getenv("OLLAMA_TIMEOUT_S", "120")))
    if provider == "anthropic":
        return AnthropicLLM(model or "claude-opus-5-5",
                            api_key_env=os.getenv("BIG_LLM_API_KEY_ENV", "ANTHROPIC_API_KEY"),
                            effort=os.getenv("BIG_LLM_EFFORT", "low"))
    raise ValueError(f"unknown LLM provider in {spec!r}")
