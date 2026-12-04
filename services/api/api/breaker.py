"""Circuit breaker, one per model provider.

closed     calls go through; consecutive failures are counted
open       after `failure_threshold` consecutive failures: calls are rejected at once for `reset_after_s`
half_open  after the cool-down one trial call is let through; success closes, failure re-opens

Fail-fast matters here because a dead Ollama otherwise costs every request a connect timeout
before the fallback model is tried.
"""
from __future__ import annotations

import time
from collections.abc import Callable


class CircuitBreaker:
    def __init__(self, name: str, failure_threshold: int = 3, reset_after_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic):
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_after_s = reset_after_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._trial_in_flight = False

    @property
    def state(self) -> str:
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.reset_after_s:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        s = self.state
        if s == "closed":
            return True
        if s == "half_open" and not self._trial_in_flight:
            self._trial_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._trial_in_flight = False

    def record_failure(self) -> None:
        self._trial_in_flight = False
        self._failures += 1
        if self._opened_at is not None or self._failures >= self.failure_threshold:
            self._opened_at = self._clock()

    def snapshot(self) -> dict:
        return {"state": self.state, "consecutive_failures": self._failures}
