"""Deterministic extractive model. Default in tests and CI: no keys, no network.

For each usable source it picks the sentence that best overlaps the question and quotes it
verbatim with its offsets. ``mock:fail`` always raises, to exercise fallback and degraded mode.
"""
from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator

from api.llm.base import Generation, ProviderUnavailable, Quote, Source, UsageToken, build_prompt
from shared.embedding import tokenize

# A sentence ends at . ! or ? followed by whitespace or the end; "3.9" or "U.S." do not end one.
_SENTENCE = re.compile(r"(?:[^.!?\n]|[.!?](?=[^\s.!?]))+[.!?]*")


class MockLLM:
    """Fake model that answers by quoting the best-matching sentence of each source. Deterministic,
    so tests and the evaluation gate give the same result on every run.
    """
    def __init__(self, variant: str = "small", max_sources: int = 2, fail: bool = False, delay_s: float = 0.0):
        self.name = f"mock-extractive-v1:{variant}"
        self.max_sources = max_sources
        self.fail = fail
        self.delay_s = delay_s

    def available(self) -> bool:
        return True

    async def generate(self, question: str, sources: list[Source]) -> Generation:
        """Pick up to ``max_sources`` sources, quote the sentence of each that shares most words
        with the question, and cite it. Skips a source whose correcting article is also present,
        and sources that share no words with the question.
        """
        if self.fail:
            raise ProviderUnavailable(f"{self.name} configured to fail")
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        prompt = build_prompt(question, sources)
        present = {s.article_id for s in sources}
        # Skip a source when the article that supersedes it is also among the sources.
        usable = [s for s in sources if not (set(s.superseded_by) & present)]
        q = set(tokenize(question))
        quotes: list[Quote] = []
        parts: list[str] = []
        for s in usable[: self.max_sources]:
            best = max(
                (m for m in _SENTENCE.finditer(s.text) if m.group().strip()),
                # most question words in common; on a tie, the earlier sentence
                key=lambda m: (len(q & set(tokenize(m.group()))), -m.start()),
                default=None,
            )
            if best is None or not q & set(tokenize(best.group())):
                continue  # nothing in this source touches the question: do not quote it
            raw = best.group()
            lead = len(raw) - len(raw.lstrip())
            sent = raw.strip()
            start = s.char_start + best.start() + lead
            quotes.append(Quote(s.n, s.chunk_id, sent, start, start + len(sent)))
            parts.append(f'According to {s.source} ({s.published_at[:10]}), "{sent}" [{s.n}]')
        text = " ".join(parts) if parts else "I could not find this in the available articles."
        return Generation(
            text=text,
            model=self.name,
            quotes=quotes,
            usage={"prompt_tokens": len(prompt.split()), "completion_tokens": len(text.split())},
        )

    async def complete(self, system: str, user: str) -> Generation:
        """The mock cannot plan or write freely: an empty text tells agents to use their heuristic."""
        if self.fail:
            raise ProviderUnavailable(f"{self.name} configured to fail")
        return Generation(text="", model=self.name)

    async def stream(self, question: str, sources: list[Source]) -> AsyncIterator[str]:
        gen = await self.generate(question, sources)
        for word in re.findall(r"\S+\s*", gen.text):
            yield word
        yield UsageToken(gen.usage, gen.model)
