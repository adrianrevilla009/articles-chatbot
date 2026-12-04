"""Small local model through Ollama's HTTP API (https://github.com/ollama/ollama/blob/main/docs/api.md).

Ollama runs on the host, not in Compose: containers reach it at http://host.docker.internal:11434.
"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from api.llm.base import SYSTEM_PROMPT, Generation, ProviderUnavailable, Source, build_prompt


class OllamaLLM:
    def __init__(self, model: str, base_url: str, timeout_s: float = 120.0, num_ctx: int = 4096,
                 client: httpx.AsyncClient | None = None):
        self.model = model
        self.name = f"ollama:{model}"
        self.num_ctx = num_ctx
        # CPU inference is slow: short connect timeout to fail fast when Ollama is down, long read timeout.
        self.http = client or httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(timeout_s, connect=2.0)
        )

    def available(self) -> bool:
        return True

    def _body(self, question: str, sources: list[Source], stream: bool) -> dict:
        return self._chat(SYSTEM_PROMPT, build_prompt(question, sources), stream)

    def _chat(self, system: str, user: str, stream: bool) -> dict:
        return {
            "model": self.model,
            "stream": stream,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "num_ctx": self.num_ctx},
        }

    async def generate(self, question: str, sources: list[Source]) -> Generation:
        return await self._post(self._body(question, sources, stream=False))

    async def complete(self, system: str, user: str) -> Generation:
        return await self._post(self._chat(system, user, stream=False))

    async def _post(self, body: dict) -> Generation:
        try:
            r = await self.http.post("/api/chat", json=body)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise ProviderUnavailable(f"{self.name}: {e!r}") from e
        data = r.json()
        return Generation(
            text=data["message"]["content"].strip(),
            model=self.name,
            usage={"prompt_tokens": data.get("prompt_eval_count", 0), "completion_tokens": data.get("eval_count", 0)},
        )

    async def stream(self, question: str, sources: list[Source]) -> AsyncIterator[str]:
        try:
            async with self.http.stream("POST", "/api/chat", json=self._body(question, sources, stream=True)) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if text := chunk.get("message", {}).get("content"):
                        yield text
                    if chunk.get("done"):
                        break
        except httpx.HTTPError as e:
            raise ProviderUnavailable(f"{self.name}: {e!r}") from e
