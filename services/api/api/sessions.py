"""Rephrase detection: did the user have to ask the same thing again?

Clients may send a ``session_id``. The last question of each session is kept in Redis for ten
minutes; a new question that repeats most of its words, or is very close to it as a vector, counts
as a rephrase. Exact repeats count too. The thresholds are heuristics: check them by hand against a
sample of real sessions (docs/EVALUATION.md, manual checks).
"""
from __future__ import annotations

import hashlib
import json
import logging

from shared.embedding import tokenize

log = logging.getLogger("api.sessions")

WINDOW_S = 600
MIN_SHARED_WORDS = 2
WORD_OVERLAP = 0.6   # shared words / words of the shorter question
VECTOR_SIMILARITY = 0.85


def is_rephrase(prev: str, prev_vec: list[float], cur: str, cur_vec: list[float]) -> bool:
    """True when ``cur`` asks roughly what ``prev`` asked."""
    a, b = set(tokenize(prev)), set(tokenize(cur))
    shared = len(a & b)
    if shared >= MIN_SHARED_WORDS and shared / min(len(a), len(b)) >= WORD_OVERLAP:
        return True
    return sum(x * y for x, y in zip(prev_vec, cur_vec)) >= VECTOR_SIMILARITY


class RephraseTracker:
    """Remembers the last (already PII-scrubbed) question per session."""
    def __init__(self, redis):
        self.r = redis

    async def check(self, consumer: str | None, session_id: str | None, question: str, vec: list[float]) -> bool | None:
        """True or False for a question in a session, None when it cannot be judged (no session id or
        no Redis). Never raises: this is a metric, not part of the answer.
        """
        if not self.r or not session_id:
            return None
        key = "sess:" + hashlib.sha256(json.dumps([consumer, session_id]).encode()).hexdigest()[:32]
        try:
            raw = await self.r.getset(key, json.dumps({"q": question, "v": vec}))
            await self.r.expire(key, WINDOW_S)
        except Exception as e:  # noqa: BLE001
            log.warning("rephrase check skipped: %r", e)
            return None
        if not raw:
            return False
        prev = json.loads(raw)
        return is_rephrase(prev["q"], prev["v"], question, vec)
