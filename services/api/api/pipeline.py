"""The /v1/ask request flow, shared by the REST and WebSocket endpoints.

    preprocess -> cache -> retrieve -> generate (router) -> postprocess -> cache store

Outcomes (``mode`` in the response):
    generated   an answer that passed the faithfulness gate
    abstained   the model said the sources do not answer the question (passes the gate)
    no_sources  retrieval found nothing, or nothing related enough to the question; no model call
    degraded    every model failed, or the gate failed even after escalating to the big model:
                the response carries the retrieved sources and no generated summary
"""
from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from api.cache import AnswerCache
from api.llm.base import Generation, Source
from api.observability import PII_LEAKS, PII_REDACTED
from api.postprocess import check_answer
from api.preprocess import preprocess, quarantine_reason
from api.router import AllModelsFailed, ModelRouter
from api.sessions import RephraseTracker
from shared.embedding import tokenize
from shared.pii import mask_pii

Emit = Callable[[dict], Awaitable[None]]

DEGRADED_TEXT = (
    "The answer generator is unavailable right now, so here are the most relevant articles "
    "instead of a summary."
)
NO_SOURCES_TEXT = "I could not find this in the available articles."


# Hybrid search always returns something, so "found nothing" needs a floor: the best chunk must share at
# least this part of the question's words. Low on purpose, it only stops questions that have nothing to
# do with the archive. Lexical, so set it to 0 when users ask in another language than the articles.
MIN_EVIDENCE = float(os.getenv("MIN_EVIDENCE", "0.25"))


class Blocked(Exception):
    """The injection screen blocked the question. Turned into HTTP 400 by the app."""
    def __init__(self, rules: list[str]):
        super().__init__("request blocked by the prompt-injection screen")
        self.rules = rules


class RetrievalDown(Exception):
    """The retrieval service could not be reached or failed. Turned into HTTP 503."""


@dataclass
class AskInput:
    """A validated question, independent of whether it came over REST or WebSocket."""
    question: str
    k: int
    filters: dict[str, Any]
    request_id: str
    use_cache: bool = True
    include_contexts: bool = False  # applied by the app, see run_ask
    access: list[str] = field(default_factory=lambda: ["public"])  # reader groups, see api/access.py
    consumer: str | None = None
    session_id: str | None = None


async def _noop(_: dict) -> None:
    """Default ``emit``: REST requests have nobody to send progress events to."""
    return


class AskPipeline:
    """Runs one question through every stage. One instance is shared by all requests."""
    def __init__(self, retrieval: httpx.AsyncClient, router: ModelRouter, cache: AnswerCache, embedder,
                 rephrases: RephraseTracker | None = None):
        self.retrieval = retrieval
        self.router = router
        self.cache = cache
        self.embedder = embedder
        self.rephrases = rephrases or RephraseTracker(None)

    async def _retrieve(self, inp: AskInput, question: str) -> dict:
        """Ask the retrieval service for the top chunks, forwarding the request id so logs can be
        joined.
        """
        try:
            r = await self.retrieval.post(
                "/v1/search",
                json={"query": question, "k": inp.k, "filters": inp.filters, "access": inp.access},
                headers={"x-request-id": inp.request_id},
            )
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise RetrievalDown(str(e)) from e
        return r.json()

    async def run(self, inp: AskInput, emit: Emit = _noop, stream_tokens: bool = False) -> dict:
        """Answer one question. Returns a dict shaped like AskResponse. ``emit`` receives progress
        events (WebSocket only); with ``stream_tokens`` the answer is streamed token by token.
        """
        started = time.perf_counter()
        out = await self._run(inp, emit, stream_tokens, started)
        out["usage"] = _usage(out.get("attempts", []))
        out["timings_ms"]["total"] = _ms(started)
        return out

    async def _run(self, inp: AskInput, emit: Emit, stream_tokens: bool, started: float) -> dict:
        """The stages of one question, in order."""
        t: dict[str, float] = {}
        clock = time.perf_counter

        # ---- 1. preprocess: scrub PII, screen for injection, pick small or big model ----------
        t0 = clock()
        pre = preprocess(inp.question)
        t["preprocess"] = _ms(t0)
        pre_info = {"pii_redacted": pre.pii, "injection_rules": pre.injection.rules,
                    "route": pre.route.model, "route_reasons": pre.route.reasons}
        await emit({"type": "stage", "stage": "preprocess", **pre_info})
        if pre.injection.blocked:
            raise Blocked(pre.injection.rules)

        # ---- 2. cache: exact or semantic hit returns right here -----------------------------
        # The question vector is computed once and reused for the cache lookup and the cache store.
        t0 = clock()
        vec = (await asyncio.to_thread(self.embedder.embed, [pre.question], "query"))[0]
        rephrased = await self.rephrases.check(inp.consumer, inp.session_id, pre.question, vec)
        version = await self.cache.corpus_version()
        # Reader groups are part of the cache scope: an answer built from restricted articles must
        # never be served to someone who cannot open them.
        scope = {**inp.filters, "access": inp.access}
        hit = await self.cache.get(pre.question, vec, version, inp.k, scope) if inp.use_cache else None
        t["cache"] = _ms(t0)
        await emit({"type": "stage", "stage": "cache", "hit": hit[0] if hit else None})
        if hit:
            kind, cached = hit
            return {**cached, "request_id": inp.request_id, "cache": kind, "preprocess": pre_info,
                    "attempts": [], "rephrased": rephrased, "timings_ms": t}

        # ---- 3. retrieve: hybrid search in the retrieval service ----------------------------
        t0 = clock()
        found = await self._retrieve(inp, pre.question)
        t["retrieve"] = _ms(t0)
        hits = found["hits"]
        await emit({"type": "stage", "stage": "retrieve", "hits": len(hits)})
        # Indirect injection: drop retrieved chunks whose text contains attack phrases, so they never
        # reach the model. `r := ...` assigns and tests in one step: keep the chunk id when rules matched.
        quarantined = {h["chunk_id"]: r for h in hits if (r := quarantine_reason(h["text"]))}
        hits = [h for h in hits if h["chunk_id"] not in quarantined]
        # Personal data in the articles is covered before the model, the client or the cache sees it.
        # The mask keeps the length, so quote offsets into the article body stay right.
        hits = [_mask_hit(h) for h in hits]
        # Sources are numbered from 1: the model cites them as [1], [2], ...
        sources = [_source(i, h) for i, h in enumerate(hits, 1)]
        retrieval_info = _retrieval_info(found, hits)
        if quarantined:
            retrieval_info["quarantined"] = quarantined
        base = {"request_id": inp.request_id, "cache": "miss", "preprocess": pre_info, "rephrased": rephrased,
                "retrieval": retrieval_info, "timings_ms": t}
        # Always kept (and cached), so a cached answer can still serve a request that wants them; the
        # app drops both unless the client asked with include_contexts.
        retrieval_info["candidates"] = found["candidates"]
        base["contexts"] = [{"n": s.n, "chunk_id": s.chunk_id, "text": s.text, "char_start": s.char_start}
                            for s in sources]

        if not hits or _evidence(pre.question, hits) < MIN_EVIDENCE:
            return {**base, "mode": "no_sources", "answer": NO_SOURCES_TEXT, "citations": [], "quotes": [],
                    "model": None, "attempts": [], "postprocess": None}

        # ---- 4. generate: the router walks the model chain for this route --------------------
        t0 = clock()
        attempts: list[dict] = []
        try:
            if stream_tokens:
                gen = await self._stream(pre.question, sources, pre.route.model, attempts, emit, t, started)
            else:
                res = await self.router.generate(pre.question, sources, pre.route.model)
                gen, attempts = res.generation, res.attempts
        except AllModelsFailed as e:
            t["generate"] = _ms(t0)
            return self._degraded(base, hits, e.attempts, "all_models_failed")
        t["generate"] = _ms(t0)

        # ---- 5. postprocess: citations, verbatim quotes, faithfulness gate --------------------
        await emit({"type": "stage", "stage": "postprocess"})
        t0 = clock()
        check = check_answer(gen, sources)
        if not check.passed and not stream_tokens and pre.route.model == "small":
            # One escalation: a failed small-model answer gets one try on the big model.
            # Exclude the slot that wrote the rejected answer, so the retry uses a different model.
            used = {a["slot"] for a in attempts if a["outcome"] == "ok"}
            try:
                res = await self.router.generate(pre.question, sources, "big", exclude=used)
                attempts += [{**a, "escalation": True} for a in res.attempts]
                gen, check = res.generation, check_answer(res.generation, sources)
            except AllModelsFailed as e:
                attempts += [{**a, "escalation": True} for a in e.attempts]
        t["postprocess"] = _ms(t0)
        if not check.passed:
            out = self._degraded(base, hits, attempts, "faithfulness_gate")
            out["postprocess"] = check.summary()
            out["rejected_answer"] = _final_pii_check(gen.text)
            return out

        # ---- 6. success: return only the sources the answer actually cites, and cache it --------
        cited = set(check.cited)
        out = {
            **base,
            "mode": "abstained" if check.abstained else "generated",
            "answer": _final_pii_check(gen.text),
            "citations": [_citation(i, h) for i, h in enumerate(hits, 1) if i in cited],
            "quotes": [q.__dict__ for q in check.quotes],
            "model": gen.model,
            "attempts": attempts,
            "postprocess": check.summary(),
        }
        if inp.use_cache:
            await self.cache.put(pre.question, vec, version, inp.k, scope,
                                 # per-request fields are not cached; they are set fresh on a hit
                                 {k: v for k, v in out.items()
                                  if k not in ("request_id", "timings_ms", "cache", "preprocess", "attempts", "rephrased")})
        return out

    async def _stream(self, question: str, sources: list[Source], route: str, attempts: list[dict],
                      emit: Emit, timings: dict[str, float], started: float) -> Generation:
        """Stream the answer through the router, forwarding each token to the client, and return the
        full text for the checks. Records the time to first token, counted from the request.
        """
        parts: list[str] = []
        model_name = ""
        await emit({"type": "stage", "stage": "generate"})
        async for model_name, tok in self.router.stream(question, sources, route, attempts):
            if not parts:
                timings["first_token"] = _ms(started)
            parts.append(tok)
            await emit({"type": "token", "text": tok})
        return Generation(text="".join(parts).strip(), model=model_name)

    def _degraded(self, base: dict, hits: list[dict], attempts: list[dict], reason: str) -> dict:
        """Build a degraded response: a fixed notice instead of a summary, and every retrieved
        source as a citation.
        """
        return {**base, "mode": "degraded", "degraded_reason": reason, "answer": DEGRADED_TEXT,
                "citations": [_citation(i, h) for i, h in enumerate(hits, 1)], "quotes": [],
                "model": None, "attempts": attempts, "postprocess": None}


def _evidence(question: str, hits: list[dict]) -> float:
    """Largest share of the question's words found in one retrieved chunk or its title."""
    words = set(tokenize(question))
    if not words:
        return 1.0  # nothing to compare; let the model decide
    return max(len(words & set(tokenize(f"{h['title']} {h['text']}"))) for h in hits) / len(words)


def _mask_hit(h: dict) -> dict:
    """The hit with personal data in its text and title covered."""
    text, kinds = mask_pii(h["text"])
    title, title_kinds = mask_pii(h["title"])
    for kind in kinds + title_kinds:
        PII_REDACTED.labels("source", kind).inc()
    return {**h, "text": text, "title": title} if kinds or title_kinds else h


def _final_pii_check(answer: str) -> str:
    """Last line of defence. The model saw no personal data, so anything found here was made up or
    slipped through: cover it and count it as a leak (alert PiiLeak).
    """
    masked, kinds = mask_pii(answer)
    if kinds:
        PII_LEAKS.inc()
    return masked


def _usage(attempts: list[dict]) -> dict[str, Any]:
    """Tokens and cost of one question over all its model calls. The cost is None when any call used
    a model without a configured price.
    """
    ok = [a for a in attempts if a["outcome"] == "ok"]
    costs = [a["cost_eur"] for a in ok]
    return {"prompt_tokens": sum(a["usage"].get("prompt_tokens", 0) for a in ok),
            "completion_tokens": sum(a["usage"].get("completion_tokens", 0) for a in ok),
            "cost_eur": None if None in costs else round(sum(costs), 6)}


def _source(i: int, h: dict) -> Source:
    """Turn retrieval hit number ``i`` into a Source for the prompt."""
    return Source(n=i, article_id=h["article_id"], chunk_id=h["chunk_id"], title=h["title"], source=h["source"],
                  published_at=h["published_at"], text=h["text"], char_start=h["char_start"],
                  superseded_by=h.get("superseded_by", []))


def _citation(i: int, h: dict) -> dict:
    """Turn retrieval hit number ``i`` into a Citation for the response, with a 280-character
    snippet.
    """
    return {"n": i, "article_id": h["article_id"], "chunk_id": h["chunk_id"], "title": h["title"], "url": h["url"],
            "source": h["source"], "published_at": h["published_at"], "superseded_by": h.get("superseded_by", []),
            "snippet": h["text"][:280]}


def _retrieval_info(found: dict, hits: list[dict]) -> dict:
    """The debugging block of the response: which embedder and reranker ran, and each hit's scores
    and per-store ranks.
    """
    return {
        "embedder": found["embedder"],
        "reranker": found["reranker"],
        "hits": [{"n": i, "chunk_id": h["chunk_id"], "rrf_score": h["rrf_score"], "rerank_score": h["rerank_score"],
                  "ranks": h["ranks"]} for i, h in enumerate(hits, 1)],
        "timings_ms": found["timings_ms"],
    }


def _ms(t0: float) -> float:
    """Milliseconds since ``t0``, rounded."""
    return round((time.perf_counter() - t0) * 1000, 2)
