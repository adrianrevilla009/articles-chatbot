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

# [n] or [n, m]: a citation marker.
_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# A quoted span of at least 8 characters ("..." or curly quotes) directly followed by citation(s).
_QUOTE = re.compile(r"[\"“]([^\"”]{8,}?)[\"”]\s*((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)")
# Sentence: a terminator ends it only when followed by whitespace, "[" or the end ("3.9" does not).
_SENT = re.compile(r"(?:[^.!?]|[.!?](?![\s\[]|$))+[.!?]*(?:\s*\[\d+(?:\s*,\s*\d+)*\])*[.!?]*")
# Phrases a model uses to say the sources do not answer the question.
_ABSTAIN = re.compile(r"\b(could not find|couldn't find|do(es)? not (contain|mention|say)|no information|not in the (articles|sources))\b", re.I)
# Words that do not count as content: "According to X, ..." should not need support from the source.
_FILLER = frozenset("according reported said says report reports source sources article articles".split())


@dataclass
class CheckResult:
    """Verdict of check_answer, with the details that explain it."""
    passed: bool
    abstained: bool
    faithfulness: float
    invalid_citations: list[int] = field(default_factory=list)
    unverified_quotes: list[str] = field(default_factory=list)
    unsupported_sentences: list[str] = field(default_factory=list)
    cited: list[int] = field(default_factory=list)
    quotes: list[Quote] = field(default_factory=list)

    def summary(self) -> dict:
        """The part of the verdict returned to the client in the ``postprocess`` field."""
        return {
            "passed": self.passed,
            "abstained": self.abstained,
            "faithfulness": round(self.faithfulness, 3),
            "invalid_citations": self.invalid_citations,
            "unverified_quotes": self.unverified_quotes,
            "unsupported_sentences": self.unsupported_sentences,
        }


def _nums(group: str) -> list[int]:
    """All citation numbers in a match like "1, 3"."""
    return [int(x) for x in re.findall(r"\d+", group)]


def _strip_citations(s: str) -> str:
    """Remove [n] markers so they are not counted as words of the sentence."""
    return _CITE.sub("", s)


def check_answer(gen: Generation, sources: list[Source]) -> CheckResult:
    """Check a generated answer against the sources it was given. See the module docstring for the
    three checks and the thresholds.
    """
    by_n = {s.n: s for s in sources}
    text = gen.text
    # ---- 1. citations: every [n] must refer to a source we actually gave the model ----
    cited = sorted({n for m in _CITE.finditer(text) for n in _nums(m.group(1))})
    invalid = [n for n in cited if n not in by_n]
    # An abstention counts only if it cites nothing: "I could not find X [2]" is a contradiction.
    abstained = bool(_ABSTAIN.search(text)) and not cited

    # quotes: trust offsets a provider computed only after re-checking them
    quotes: list[Quote] = []
    unverified: list[str] = []
    # ---- 2. quotes: each quoted span must appear verbatim in the source it cites ----
    # The mock model reports its quotes directly; for real models we find "..." [n] in the text.
    candidates = [(q.text, q.n) for q in gen.quotes] or [
        (m.group(1).strip(), _nums(m.group(2))[0]) for m in _QUOTE.finditer(text)
    ]
    for qtext, n in candidates:
        src = by_n.get(n)
        pos = src.text.find(qtext) if src else -1
        if pos < 0:
            unverified.append(qtext)
            continue
        # `pos` is the offset inside the chunk; adding the chunk's own offset gives the offset in the
        # full article body, which is what the client and the evaluation check against.
        start = src.char_start + pos
        quotes.append(Quote(n, src.chunk_id, qtext, start, start + len(qtext)))

    # ---- 3. faithfulness: is each sentence backed by the sources it cites? ----
    sentences = [s.strip() for s in _SENT.findall(text) if s.strip()]
    unsupported: list[str] = []
    for sent in sentences:
        nums = [n for m in _CITE.finditer(sent) for n in _nums(m.group(1)) if n in by_n]
        words = {w for w in tokenize(_strip_citations(sent)) if w not in _FILLER and len(w) > 1}
        if not words:
            continue
        if not nums:
            # A sentence without a citation is unsupported, unless it is the "could not find" sentence.
            if not _ABSTAIN.search(sent):
                unsupported.append(sent)
            continue
        # The model also sees each source's title, publisher and date, so those words count as support.
        src_words = set().union(*(
            set(tokenize(f"{by_n[n].text} {by_n[n].title} {by_n[n].source} {by_n[n].published_at[:10]}"))
            for n in nums
        ))
        # Example: 4 content words, 3 found in the cited sources = 0.75 >= 0.5, supported.
        if len(words & src_words) / len(words) < SUPPORT_THRESHOLD:
            unsupported.append(sent)
    scored = [s for s in sentences if tokenize(_strip_citations(s))]
    # Share of sentences that are supported (1.0 when there are none to score).
    faithfulness = 1.0 if not scored else 1 - len(unsupported) / len(scored)

    passed = abstained or (
        bool(cited) and not invalid and not unverified and faithfulness >= GATE_THRESHOLD
    )
    return CheckResult(passed, abstained, faithfulness, invalid, unverified, unsupported, cited, quotes)
