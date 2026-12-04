import asyncio

import fakeredis

from api.cache import AnswerCache
from shared.embedding import HashingEmbedder

E = HashingEmbedder()


def vec(q):
    return E.embed([q], "query")[0]


def test_exact_then_semantic_hit_and_version_invalidation():
    async def go():
        c = AnswerCache(fakeredis.FakeAsyncRedis(), semantic_threshold=0.8)
        q = "What was Acme third-quarter revenue?"
        assert await c.get(q, vec(q), "0", 5, {}) is None
        await c.put(q, vec(q), "0", 5, {}, {"answer": "3.9"})
        exact = await c.get("  what was acme third-quarter revenue ", vec(q), "0", 5, {})
        q2 = "Acme third-quarter revenue, what was it?"
        sem = await c.get(q2, vec(q2), "0", 5, {})
        other_filters = await c.get(q, vec(q), "0", 5, {"section": "tech"})
        new_version = await c.get(q, vec(q), "1", 5, {})
        unrelated = await c.get("Solent wind farm delay", vec("Solent wind farm delay"), "0", 5, {})
        return exact, sem, other_filters, new_version, unrelated

    exact, sem, other, newv, unrelated = asyncio.run(go())
    assert exact == ("exact", {"answer": "3.9"})
    assert sem and sem[0] == "semantic"
    assert other is None and newv is None and unrelated is None


def test_cache_fails_open():
    class Broken:
        async def get(self, *_):
            raise ConnectionError("redis down")

    async def go():
        c = AnswerCache(Broken())
        return await c.get("q", vec("q"), "0", 5, {}), await c.corpus_version(), c.errors

    assert asyncio.run(go()) == (None, "0", 2)
