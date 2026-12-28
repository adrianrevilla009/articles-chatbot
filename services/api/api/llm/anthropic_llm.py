"""Big hosted model through the official Anthropic SDK.

Default model ``claude-opus-5-5``. The API key is read from the env var named by
``BIG_LLM_API_KEY_ENV`` (default ``ANTHROPIC_API_KEY``); without it the provider reports
itself unavailable and the router skips it. Server-side refusal fallbacks are on
(``fallbacks="default"``), so a policy decline is retried by the API on a fallback model
inside the same call; a decline that survives the chain raises ProviderRefused.
"""
from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

from api.llm.base import SYSTEM_PROMPT, Generation, ProviderRefused, ProviderUnavailable, Source, UsageToken, build_prompt

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _usage(msg: Any) -> dict[str, int]:
    """Token counts of a finished message."""
    return {"prompt_tokens": msg.usage.input_tokens, "completion_tokens": msg.usage.output_tokens}


class AnthropicLLM:
    """The big hosted model. Unavailable (and skipped by the router) when no API key is set."""
    def __init__(self, model: str, api_key_env: str = "ANTHROPIC_API_KEY", effort: str = "low",
                 max_tokens: int = 2048, timeout_s: float = 60.0, client: Any = None):
        self.model = model
        self.name = f"anthropic:{model}"
        self.effort = effort
        self.max_tokens = max_tokens
        self._key = os.getenv(api_key_env)
        self._client = client
        if self._client is None and self._key:
            import anthropic

            self._client = anthropic.AsyncAnthropic(api_key=self._key, timeout=timeout_s, max_retries=1)

    def available(self) -> bool:
        """True when an API key was found and a client was created."""
        return self._client is not None

    def _params(self, question: str, sources: list[Source]) -> dict[str, Any]:
        """Request parameters for an answer: the shared system prompt and the numbered sources."""
        return self._chat(SYSTEM_PROMPT, build_prompt(question, sources))

    def _chat(self, system: str, user: str) -> dict[str, Any]:
        """Request parameters for one system + user exchange."""
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            # Q&A over a handful of sources does not need deep thinking; tune per route if eval says so.
            "output_config": {"effort": self.effort},
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }

    async def generate(self, question: str, sources: list[Source]) -> Generation:
        """Answer a question from sources in one call."""
        return await self._create(self._params(question, sources))

    async def complete(self, system: str, user: str) -> Generation:
        """Free-form completion, used by the research planner and writer."""
        return await self._create(self._chat(system, user))

    async def _create(self, params: dict[str, Any]) -> Generation:
        """Send the request and convert the result. HTTP and connection errors become
        ProviderUnavailable (the breaker counts them); a refusal becomes ProviderRefused (the
        breaker does not).
        """
        if not self.available():
            raise ProviderUnavailable(f"{self.name}: no API key configured")
        import anthropic

        try:
            msg = await self._client.beta.messages.create(**params)
        except anthropic.APIStatusError as e:
            raise ProviderUnavailable(f"{self.name}: HTTP {e.status_code}") from e
        except anthropic.APIConnectionError as e:
            raise ProviderUnavailable(f"{self.name}: connection error") from e
        if msg.stop_reason == "refusal":
            raise ProviderRefused(f"{self.name}: refused")
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        return Generation(
            text=text,
            model=f"anthropic:{msg.model}",
            usage=_usage(msg),
        )

    async def stream(self, question: str, sources: list[Source]) -> AsyncIterator[str]:
        """Stream answer text as it is generated, for the WebSocket endpoint."""
        if not self.available():
            raise ProviderUnavailable(f"{self.name}: no API key configured")
        import anthropic

        try:
            async with self._client.beta.messages.stream(**self._params(question, sources)) as s:
                async for text in s.text_stream:
                    yield text
                final = await s.get_final_message()
        except anthropic.APIStatusError as e:
            raise ProviderUnavailable(f"{self.name}: HTTP {e.status_code}") from e
        except anthropic.APIConnectionError as e:
            raise ProviderUnavailable(f"{self.name}: connection error") from e
        if final.stop_reason == "refusal":
            raise ProviderRefused(f"{self.name}: refused")
        yield UsageToken(_usage(final), f"anthropic:{final.model}")
