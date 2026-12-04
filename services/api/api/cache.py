"""Answer cache in Redis: exact match first, then semantic match.

Key parts: scrubbed question (normalised), k, filters, and the corpus version. The ingestion
worker increments ``corpus:version`` after every indexed batch, so any new or corrected article
invalidates every cached answer at once. Coarse, but it can never serve an answer that ignores
a correction, which matters more here than hit rate.

Semantic match: the question embedding is compared with the most recent entries for the same
filters and corpus version; cosine >= threshold counts as a hit. With the default hashing
embedder this catches rewordings and reordering, not paraphrases; a real embedder catches more.

Only answers that passed the faithfulness gate are stored. Redis errors never fail a request.
"""
from __future__ import annotations

import hashlib
import json
import logging
import struct
from typing import Any

log = logging.getLogger("api.cache")

VERSION_KEY = "corpus:version"


def _norm(q: str) -> str:
    """Normalise a question for the exact key: lowercase, single spaces, no trailing punctuation."""
    return " ".join(q.lower().strip(" ?!.").split())


def _pack(vec: list[float]) -> bytes:
    """Encode a vector as compact float32 bytes for storage in Redis."""
    return struct.pack(f"{len(vec)}f", *vec)


def _unpack(b: bytes) -> list[float]:
    """Decode bytes written by _pack back into a vector."""
    return list(struct.unpack(f"{len(b) // 4}f", b))


class AnswerCache:
    """Answer cache in Redis. With ``redis=None`` every lookup is a miss and every store is a no-op."""
    def __init__(self, redis, ttl_s: int = 3600, semantic_threshold: float = 0.95, semantic_scan: int = 200):
        self.r = redis
        self.ttl_s = ttl_s
        self.threshold = semantic_threshold
        self.scan = semantic_scan
        self.errors = 0

    async def corpus_version(self) -> str:
        """Current corpus version from Redis ("0" if Redis is missing or down)."""
        try:
            return (await self.r.get(VERSION_KEY) or b"0").decode() if self.r else "0"
        except Exception as e:  # noqa: BLE001
            self._err(e)
            return "0"

    def _scope(self, version: str, k: int, filters: dict[str, Any]) -> str:
        """Short hash of everything besides the question that changes the answer: corpus version, k
        and filters. Exact and semantic lookups only search inside one scope.
        """
        return hashlib.sha256(json.dumps([version, k, filters], sort_keys=True).encode()).hexdigest()[:16]

    def _key(self, scope: str, question: str) -> str:
        """Redis key for the exact-match entry of a question within a scope."""
        return f"ans:{scope}:{hashlib.sha256(_norm(question).encode()).hexdigest()[:24]}"

    async def get(self, question: str, vec: list[float], version: str, k: int,
                  filters: dict[str, Any]) -> tuple[str, dict] | None:
        """Look up a cached answer. Returns ("exact" or "semantic", answer) or None. Never raises."""
        if not self.r:
            return None
        scope = self._scope(version, k, filters)
        try:
            # 1) Exact: same normalised question in the same scope.
            raw = await self.r.get(self._key(scope, question))
            if raw:
                return "exact", json.loads(raw)
            # 2) Semantic: compare with the vectors of recent questions in the same scope. Each list
            #    item is b"<answer key>|<packed vector>".
            best, best_key = 0.0, None
            for item in await self.r.lrange(f"sem:{scope}", 0, self.scan - 1):
                key, packed = item.split(b"|", 1)
                other = _unpack(packed)
                # Vectors are normalised to length 1, so their dot product is the cosine similarity
                # (1.0 = same direction, 0 = unrelated).
                sim = sum(a * b for a, b in zip(vec, other))
                if sim > best:
                    best, best_key = sim, key
            if best_key and best >= self.threshold:
                raw = await self.r.get(best_key)
                if raw:
                    return "semantic", json.loads(raw)
        except Exception as e:  # noqa: BLE001
            self._err(e)
        return None

    async def put(self, question: str, vec: list[float], version: str, k: int,
                  filters: dict[str, Any], value: dict) -> None:
        """Store an answer under its exact key and add its question vector to the scope's semantic
        list. Never raises.
        """
        if not self.r:
            return
        scope = self._scope(version, k, filters)
        key = self._key(scope, question)
        try:
            # One round trip for all four commands: the answer (with TTL), then the semantic list
            # entry, trimmed to the newest `scan` items and given the same TTL.
            pipe = self.r.pipeline()
            pipe.set(key, json.dumps(value), ex=self.ttl_s)
            pipe.lpush(f"sem:{scope}", key.encode() + b"|" + _pack(vec))
            pipe.ltrim(f"sem:{scope}", 0, self.scan - 1)
            pipe.expire(f"sem:{scope}", self.ttl_s)
            await pipe.execute()
        except Exception as e:  # noqa: BLE001
            self._err(e)

    def _err(self, e: Exception) -> None:
        """Count and log a Redis error. The cache is an optimisation, so errors never reach the
        user.
        """
        self.errors += 1
        log.warning("cache unavailable, continuing without it: %r", e)
