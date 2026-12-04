"""One interface for every model. Phase 1 ships only the mock; phase 2 adds the small
(Ollama) and big (hosted) models behind the same ``LLM`` protocol.

The mock is extractive and deterministic: for each usable source it picks the sentence
that best overlaps the question and quotes it verbatim with its offsets. That keeps tests
and CI free of keys and network, and gives the later citation check real spans to verify.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Protocol

from shared.embedding import tokenize

# A sentence ends at . ! or ? followed by whitespace or the end; "3.9" or "U.S." do not end one.
_SENTENCE = re.compile(r"(?:[^.!?\n]|[.!?](?=[^\s.!?]))+[.!?]*")


@dataclass
class Source:
    n: int  # citation number shown to the model and the user, 1-based
    article_id: str
    chunk_id: str
    title: str
    source: str
    published_at: str
    text: str
    char_start: int  # offset of `text` inside the article body
    superseded_by: list[str] = field(default_factory=list)


@dataclass
class Quote:
    n: int
    chunk_id: str
    text: str
    char_start: int  # offsets into the article body, not the chunk
    char_end: int


@dataclass
class Generation:
    text: str
    model: str
    quotes: list[Quote]
    usage: dict[str, int]


class LLM(Protocol):
    name: str

    async def generate(self, question: str, sources: list[Source]) -> Generation: ...


def build_prompt(question: str, sources: list[Source]) -> str:
    """The prompt a real model will get (phase 2). The mock does not need it, but tests pin it."""
    blocks = "\n\n".join(
        f"[{s.n}] {s.title} ({s.source}, {s.published_at[:10]})"
        + (f" [superseded by {', '.join(s.superseded_by)}]" if s.superseded_by else "")
        + f"\n{s.text}"
        for s in sources
    )
    return (
        "Answer the question using only the sources below. Cite every claim with [n]. "
        "Prefer newer sources over ones marked superseded. If the sources do not contain the answer, say so.\n\n"
        f"Sources:\n{blocks}\n\nQuestion: {question}\nAnswer:"
    )


class MockLLM:
    name = "mock-extractive-v1"

    def __init__(self, max_sources: int = 2):
        self.max_sources = max_sources

    async def generate(self, question: str, sources: list[Source]) -> Generation:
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
                key=lambda m: (len(q & set(tokenize(m.group()))), -m.start()),
                default=None,
            )
            if best is None:
                continue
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


def get_llm(spec: str | None = None) -> LLM:
    spec = spec or os.getenv("LLM", "mock")
    if spec == "mock":
        return MockLLM()
    raise ValueError(f"unknown LLM {spec!r} (phase 1 ships only 'mock')")
