"""LLM layer: one interface over the mock, Ollama (small, local) and Anthropic (big, hosted)."""
from api.llm.base import LLM, Generation, LLMError, ProviderRefused, ProviderUnavailable, Quote, Source, UsageToken, build_prompt
from api.llm.registry import make_llm

__all__ = ["LLM", "Generation", "LLMError", "ProviderRefused", "ProviderUnavailable", "Quote", "Source", "UsageToken",
           "build_prompt", "make_llm"]
