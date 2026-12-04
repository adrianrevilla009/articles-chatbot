"""Model routing, fallback and circuit breaking.

The preprocess stage labels each question ``small`` or ``big``. The router turns that into an
ordered chain of models and walks it:

    route small:  small -> small_fallback -> big
    route big:    big   -> small -> small_fallback

A model is skipped when it is not configured (no key), its breaker is open, it times out, errors,
or refuses. If every model fails, the caller degrades to sources without a generated summary.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from api.breaker import CircuitBreaker
from api.llm.base import LLM, Generation, ProviderRefused, Source

log = logging.getLogger("api.router")


class AllModelsFailed(Exception):
    def __init__(self, attempts: list[dict]):
        super().__init__("all models failed")
        self.attempts = attempts


@dataclass
class RouteResult:
    generation: Generation
    route: str
    attempts: list[dict] = field(default_factory=list)


class ModelRouter:
    def __init__(self, small: LLM | None, small_fallback: LLM | None, big: LLM | None,
                 timeout_s: float = 60.0, failure_threshold: int = 3, reset_after_s: float = 30.0):
        self.slots = {"small": small, "small_fallback": small_fallback, "big": big}
        self.timeout_s = timeout_s
        self.breakers = {
            slot: CircuitBreaker(slot, failure_threshold, reset_after_s) for slot, m in self.slots.items() if m
        }

    def chain(self, route: str) -> list[tuple[str, LLM]]:
        order = ["small", "small_fallback", "big"] if route == "small" else ["big", "small", "small_fallback"]
        return [(slot, self.slots[slot]) for slot in order if self.slots[slot] is not None]

    def _skip_reason(self, slot: str, model: LLM) -> str | None:
        if not model.available():
            return "not_configured"
        if not self.breakers[slot].allow():
            return "circuit_open"
        return None

    def _fail(self, slot: str, e: BaseException) -> str:
        if isinstance(e, ProviderRefused):
            self.breakers[slot].record_success()  # the provider is healthy, it just declined
            return "refused"
        self.breakers[slot].record_failure()
        return "timeout" if isinstance(e, asyncio.TimeoutError) else "error"

    async def generate(self, question: str, sources: list[Source], route: str,
                       exclude: set[str] = frozenset()) -> RouteResult:
        return await self._walk(route, exclude, lambda m: m.generate(question, sources))

    async def complete(self, system: str, user: str, route: str = "big") -> RouteResult:
        """Free-form call for agents. Same chain, breakers and timeouts as answers."""
        return await self._walk(route, frozenset(), lambda m: m.complete(system, user))

    async def _walk(self, route: str, exclude, call) -> RouteResult:
        attempts: list[dict] = []
        for slot, model in self.chain(route):
            if slot in exclude:
                continue
            if reason := self._skip_reason(slot, model):
                attempts.append({"slot": slot, "model": model.name, "outcome": reason})
                continue
            try:
                gen = await asyncio.wait_for(call(model), self.timeout_s)
            except Exception as e:  # noqa: BLE001 - any provider failure moves on to the next model
                outcome = self._fail(slot, e)
                log.warning("model %s failed (%s): %r", model.name, outcome, e)
                attempts.append({"slot": slot, "model": model.name, "outcome": outcome})
                continue
            self.breakers[slot].record_success()
            attempts.append({"slot": slot, "model": model.name, "outcome": "ok"})
            return RouteResult(gen, route, attempts)
        raise AllModelsFailed(attempts)

    async def stream(self, question: str, sources: list[Source], route: str,
                     attempts: list[dict]) -> AsyncIterator[tuple[str, str]]:
        """Yield (model_name, token). Falls back only before the first token: once text has been
        sent to the client, switching models would mix two answers."""
        for slot, model in self.chain(route):
            if reason := self._skip_reason(slot, model):
                attempts.append({"slot": slot, "model": model.name, "outcome": reason})
                continue
            sent = False
            try:
                agen = model.stream(question, sources).__aiter__()
                first = await asyncio.wait_for(agen.__anext__(), self.timeout_s)
                sent = True
                yield model.name, first
                async for tok in agen:
                    yield model.name, tok
            except StopAsyncIteration:
                pass
            except Exception as e:  # noqa: BLE001
                outcome = self._fail(slot, e)
                attempts.append({"slot": slot, "model": model.name, "outcome": outcome})
                if sent:
                    raise AllModelsFailed(attempts) from e
                continue
            self.breakers[slot].record_success()
            attempts.append({"slot": slot, "model": model.name, "outcome": "ok"})
            return
        raise AllModelsFailed(attempts)

    def status(self) -> dict:
        return {
            slot: {"model": m.name, "configured": m.available(), **self.breakers[slot].snapshot()}
            for slot, m in self.slots.items() if m
        }
