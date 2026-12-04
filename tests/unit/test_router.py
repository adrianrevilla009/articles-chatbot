import asyncio

import pytest

from api.breaker import CircuitBreaker
from api.llm.base import Generation, ProviderRefused, ProviderUnavailable
from api.llm.mock import MockLLM
from api.router import AllModelsFailed, ModelRouter


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_breaker_opens_after_threshold_and_half_opens_after_cooldown():
    clock = Clock()
    b = CircuitBreaker("x", failure_threshold=2, reset_after_s=10, clock=clock)
    b.record_failure()
    assert b.state == "closed" and b.allow()
    b.record_failure()
    assert b.state == "open" and not b.allow()
    clock.t = 10
    assert b.state == "half_open"
    assert b.allow() and not b.allow()  # one trial at a time
    b.record_failure()
    assert b.state == "open"
    clock.t = 20
    assert b.allow()
    b.record_success()
    assert b.state == "closed"


class Flaky:
    def __init__(self, name, exc=None, delay=0.0):
        self.name, self.exc, self.delay, self.calls = name, exc, delay, 0

    def available(self):
        return True

    async def generate(self, q, s):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.exc:
            raise self.exc
        return Generation(f"answer from {self.name}", self.name)

    async def stream(self, q, s):
        if self.exc:
            raise self.exc
        yield f"answer from {self.name}"


class NoKey(Flaky):
    def available(self):
        return False


def run(coro):
    return asyncio.run(coro)


def test_small_route_falls_back_in_order():
    small, fb, big = Flaky("s", ProviderUnavailable("down")), Flaky("f"), Flaky("b")
    res = run(ModelRouter(small, fb, big).generate("q", [], "small"))
    assert res.generation.model == "f"
    assert [a["outcome"] for a in res.attempts] == ["error", "ok"]


def test_big_route_skips_unconfigured_big_model():
    res = run(ModelRouter(Flaky("s"), None, NoKey("b")).generate("q", [], "big"))
    assert res.generation.model == "s"
    assert res.attempts[0] == {"slot": "big", "model": "b", "outcome": "not_configured"}


def test_timeout_counts_as_failure():
    r = ModelRouter(Flaky("s", delay=1), None, Flaky("b"), timeout_s=0.05)
    res = run(r.generate("q", [], "small"))
    assert res.attempts[0]["outcome"] == "timeout" and res.generation.model == "b"


def test_open_breaker_skips_the_model_without_calling_it():
    small = Flaky("s", ProviderUnavailable("down"))
    r = ModelRouter(small, None, Flaky("b"), failure_threshold=2)
    for _ in range(2):
        run(r.generate("q", [], "small"))
    res = run(r.generate("q", [], "small"))
    assert small.calls == 2 and res.attempts[0]["outcome"] == "circuit_open"
    assert r.status()["small"]["state"] == "open"


def test_refusal_moves_on_but_does_not_trip_the_breaker():
    big = Flaky("b", ProviderRefused("no"))
    r = ModelRouter(Flaky("s"), None, big, failure_threshold=1)
    res = run(r.generate("q", [], "big"))
    assert res.attempts[0]["outcome"] == "refused" and r.status()["big"]["state"] == "closed"


def test_all_failed_raises_with_attempts():
    with pytest.raises(AllModelsFailed) as e:
        run(ModelRouter(MockLLM(fail=True), None, MockLLM("big", fail=True)).generate("q", [], "small"))
    assert [a["outcome"] for a in e.value.attempts] == ["error", "error"]


def test_stream_falls_back_before_first_token():
    attempts = []

    async def go():
        r = ModelRouter(Flaky("s", ProviderUnavailable("x")), None, Flaky("b"))
        return [tok async for _, tok in r.stream("q", [], "small", attempts)]

    assert run(go()) == ["answer from b"]
    assert [a["outcome"] for a in attempts] == ["error", "ok"]
