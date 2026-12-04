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
    """Tracks one model's health and decides whether to call it at all. See the module docstring for
    the three states.
    """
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
        """Current state, computed from when the breaker opened. Nothing needs to run on a timer:
        open turns into half_open just by time passing.
        """
        if self._opened_at is None:
            return "closed"
        if self._clock() - self._opened_at >= self.reset_after_s:
            return "half_open"
        return "open"

    def allow(self) -> bool:
        """Should the router call this model now? Closed: yes. Open: no. Half-open: yes for exactly
        one trial call, no for everyone else until that trial reports back.
        """
        s = self.state
        if s == "closed":
            return True
        # Half-open: let exactly one request test the model. Everyone else is rejected until that
        # trial calls record_success (closes) or record_failure (re-opens for another cool-down).
        if s == "half_open" and not self._trial_in_flight:
            self._trial_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        """The call worked: reset the failure count and close the breaker."""
        self._failures = 0
        self._opened_at = None
        self._trial_in_flight = False

    def record_failure(self) -> None:
        """The call failed: count it, and open (or re-open) the breaker when the threshold is
        reached or when a half-open trial failed.
        """
        self._trial_in_flight = False
        self._failures += 1
        # `_opened_at is not None` means we were open or half-open: any failure then restarts the
        # cool-down. Otherwise we were closed, and open only after enough failures in a row.
        if self._opened_at is not None or self._failures >= self.failure_threshold:
            self._opened_at = self._clock()

    def snapshot(self) -> dict:
        """State and failure count, for /v1/status and the metrics."""
        return {"state": self.state, "consecutive_failures": self._failures}
