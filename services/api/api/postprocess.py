"""Checks a generated answer against its sources before it leaves the service.

1. Citation check: every [n] points at a source that was given to the model.
2. Quote check: every quoted span ("..." [n]) appears verbatim in source n. Its offsets in the
   article body are computed here, so the client can highlight it and phase 3 can re-verify.
3. Faithfulness gate: each answer sentence must cite a source and share most of its content
   words with the cited text. Lexical support is a cheap proxy for entailment; phase 3 measures
   it against Ragas faithfulness on the golden set.

The gate's verdict decides what the pipeline does next: pass, escalate to the big model, or degrade.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from api.llm.base import Generation, Quote, Source
from shared.embedding import tokenize

SUPPORT_THRESHOLD = 0.5   # share of a sentence's content words found in its cited sources
GATE_THRESHOLD = 0.8      # share of answer sentences that must be supported

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_QUOTE = re.compile(r"[\"“]([^\"”]{8,}?)[\"”]\s*((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)")
# Sentence: a terminator ends it only when followed by whitespace, "[" or the end ("3.9" does not).
_SENT = re.compile(r"(?:[^.!?]|[.!?](?![\s\[]|$))+[.!?]*(?:\s*\[\d+(?:\s*,\s*\d+)*\])*[.!?]*")
_ABSTAIN = re.compile(r"\b(could not find|couldn't find|do(es)? not (contain|mention|say)|no information|not in the (articles|sources))\b", re.I)
_FILLER = frozenset("according reported said says report reports source sources article articles".split())


@dataclass
class CheckResult:
    passed: bool
    abstained: bool
    faithfulness: float
    invalid_citations: list[int] = field(default_factory=list)
    unverified_quotes: list[str] = field(default_factory=list)
    unsupported_sentences: list[str] = field(default_factory=list)
    cited: list[int] = field(default_factory=list)
    quotes: list[Quote] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "passed": self.passed,
            "abstained": self.abstained,
            "faithfulness": round(self.faithfulness, 3),
            "invalid_citations": self.invalid_citations,
            "unverified_quotes": self.unverified_quotes,
            "unsupported_sentences": self.unsupported_sentences,
        }


def _nums(group: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", group)]


def _strip_citations(s: str) -> str:
    return _CITE.sub("", s)


def check_answer(gen: Generation, sources: list[Source]) -> CheckResult:
    by_n = {s.n: s for s in sources}
    text = gen.text
    cited = sorted({n for m in _CITE.finditer(text) for n in _nums(m.group(1))})
    invalid = [n for n in cited if n not in by_n]
    abstained = bool(_ABSTAIN.search(text)) and not cited

    # quotes: trust offsets a provider computed only after re-checking them
    quotes: list[Quote] = []
    unverified: list[str] = []
    candidates = [(q.text, q.n) for q in gen.quotes] or [
        (m.group(1).strip(), _nums(m.group(2))[0]) for m in _QUOTE.finditer(text)
    ]
    for qtext, n in candidates:
        src = by_n.get(n)
        pos = src.text.find(qtext) if src else -1
        if pos < 0:
            unverified.append(qtext)
            continue
        start = src.char_start + pos
        quotes.append(Quote(n, src.chunk_id, qtext, start, start + len(qtext)))

    sentences = [s.strip() for s in _SENT.findall(text) if s.strip()]
    unsupported: list[str] = []
    for sent in sentences:
        nums = [n for m in _CITE.finditer(sent) for n in _nums(m.group(1)) if n in by_n]
        words = {w for w in tokenize(_strip_citations(sent)) if w not in _FILLER and len(w) > 1}
        if not words:
            continue
        if not nums:
            if not _ABSTAIN.search(sent):
                unsupported.append(sent)
            continue
        # The model also sees each source's title, publisher and date, so those words count as support.
        src_words = set().union(*(
            set(tokenize(f"{by_n[n].text} {by_n[n].title} {by_n[n].source} {by_n[n].published_at[:10]}"))
            for n in nums
        ))
        if len(words & src_words) / len(words) < SUPPORT_THRESHOLD:
            unsupported.append(sent)
    scored = [s for s in sentences if tokenize(_strip_citations(s))]
    faithfulness = 1.0 if not scored else 1 - len(unsupported) / len(scored)

    passed = abstained or (
        bool(cited) and not invalid and not unverified and faithfulness >= GATE_THRESHOLD
    )
    return CheckResult(passed, abstained, faithfulness, invalid, unverified, unsupported, cited, quotes)
