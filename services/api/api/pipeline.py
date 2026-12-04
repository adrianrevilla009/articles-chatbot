"""The /v1/ask request flow, shared by the REST and WebSocket endpoints.

    preprocess -> cache -> retrieve -> generate (router) -> postprocess -> cache store

Outcomes (``mode`` in the response):
    generated   an answer that passed the faithfulness gate
    abstained   the model said the sources do not answer the question (passes the gate)
    no_sources  retrieval found nothing; no model call
    degraded    every model failed, or the gate failed even after escalating to the big model:
                the response carries the retrieved sources and no generated summary
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from api.cache import AnswerCache
from api.llm.base import Generation, Source
from api.postprocess import check_answer
from api.preprocess import preprocess, quarantine_reason
from api.router import AllModelsFailed, ModelRouter

Emit = Callable[[dict], Awaitable[None]]

DEGRADED_TEXT = (
    "The answer generator is unavailable right now, so here are the most relevant articles "
    "instead of a summary."
)
NO_SOURCES_TEXT = "I could not find this in the available articles."


class Blocked(Exception):
    def __init__(self, rules: list[str]):
        super().__init__("request blocked by the prompt-injection screen")
        self.rules = rules


class RetrievalDown(Exception):
    pass


@dataclass
class AskInput:
    question: str
    k: int
    filters: dict[str, Any]
    request_id: str
    use_cache: bool = True
    include_contexts: bool = False


async def _noop(_: dict) -> None:
    return None


class AskPipeline:
    def __init__(self, retrieval: httpx.AsyncClient, router: ModelRouter, cache: AnswerCache, embedder):
        self.retrieval = retrieval
        self.router = router
        self.cache = cache
        self.embedder = embedder

    async def _retrieve(self, inp: AskInput, question: str) -> dict:
        try:
            r = await self.retrieval.post(
                "/v1/search",
                json={"query": question, "k": inp.k, "filters": inp.filters},
                headers={"x-request-id": inp.request_id},
            )
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise RetrievalDown(str(e)) from e
        return r.json()

    async def run(self, inp: AskInput, emit: Emit = _noop, stream_tokens: bool = False) -> dict:
        t: dict[str, float] = {}
        clock = time.perf_counter

        t0 = clock()
        pre = preprocess(inp.question)
        t["preprocess"] = _ms(t0)
        pre_info = {"pii_redacted": pre.pii, "injection_rules": pre.injection.rules,
                    "route": pre.route.model, "route_reasons": pre.route.reasons}
        await emit({"type": "stage", "stage": "preprocess", **pre_info})
        if pre.injection.blocked:
            raise Blocked(pre.injection.rules)

        t0 = clock()
        vec = (await asyncio.to_thread(self.embedder.embed, [pre.question], "query"))[0]
        version = await self.cache.corpus_version()
        hit = await self.cache.get(pre.question, vec, version, inp.k, inp.filters) if inp.use_cache else None
        t["cache"] = _ms(t0)
        await emit({"type": "stage", "stage": "cache", "hit": hit[0] if hit else None})
        if hit:
            kind, cached = hit
            return {**cached, "request_id": inp.request_id, "cache": kind, "preprocess": pre_info,
                    "timings_ms": t}

        t0 = clock()
        found = await self._retrieve(inp, pre.question)
        t["retrieve"] = _ms(t0)
        hits = found["hits"]
        await emit({"type": "stage", "stage": "retrieve", "hits": len(hits)})
        quarantined = {h["chunk_id"]: r for h in hits if (r := quarantine_reason(h["text"]))}
        hits = [h for h in hits if h["chunk_id"] not in quarantined]
        sources = [_source(i, h) for i, h in enumerate(hits, 1)]
        retrieval_info = _retrieval_info(found, hits)
        if quarantined:
            retrieval_info["quarantined"] = quarantined
        base = {"request_id": inp.request_id, "cache": "miss", "preprocess": pre_info,
                "retrieval": retrieval_info, "timings_ms": t}
        if inp.include_contexts:
            base["contexts"] = [{"n": s.n, "chunk_id": s.chunk_id, "text": s.text, "char_start": s.char_start}
                                for s in sources]

        if not hits:
            return {**base, "mode": "no_sources", "answer": NO_SOURCES_TEXT, "citations": [], "quotes": [],
                    "model": None, "attempts": [], "postprocess": None}

        t0 = clock()
        attempts: list[dict] = []
        try:
            if stream_tokens:
                gen = await self._stream(pre.question, sources, pre.route.model, attempts, emit)
            else:
                res = await self.router.generate(pre.question, sources, pre.route.model)
                gen, attempts = res.generation, res.attempts
        except AllModelsFailed as e:
            t["generate"] = _ms(t0)
            return self._degraded(base, hits, e.attempts, "all_models_failed")
        t["generate"] = _ms(t0)

        await emit({"type": "stage", "stage": "postprocess"})
        t0 = clock()
        check = check_answer(gen, sources)
        if not check.passed and not stream_tokens and pre.route.model == "small":
            # One escalation: a failed small-model answer gets one try on the big model.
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
            out["rejected_answer"] = gen.text
            return out

        cited = set(check.cited)
        out = {
            **base,
            "mode": "abstained" if check.abstained else "generated",
            "answer": gen.text,
            "citations": [_citation(i, h) for i, h in enumerate(hits, 1) if i in cited],
            "quotes": [q.__dict__ for q in check.quotes],
            "model": gen.model,
            "attempts": attempts,
            "postprocess": check.summary(),
        }
        if inp.use_cache:
            await self.cache.put(pre.question, vec, version, inp.k, inp.filters,
                                 {k: v for k, v in out.items()
                                  if k not in ("request_id", "timings_ms", "cache", "preprocess")})
        return out

    async def _stream(self, question: str, sources: list[Source], route: str, attempts: list[dict],
                      emit: Emit) -> Generation:
        parts: list[str] = []
        model_name = ""
        await emit({"type": "stage", "stage": "generate"})
        async for model_name, tok in self.router.stream(question, sources, route, attempts):
            parts.append(tok)
            await emit({"type": "token", "text": tok})
        return Generation(text="".join(parts).strip(), model=model_name)

    def _degraded(self, base: dict, hits: list[dict], attempts: list[dict], reason: str) -> dict:
        return {**base, "mode": "degraded", "degraded_reason": reason, "answer": DEGRADED_TEXT,
                "citations": [_citation(i, h) for i, h in enumerate(hits, 1)], "quotes": [],
                "model": None, "attempts": attempts, "postprocess": None}


def _source(i: int, h: dict) -> Source:
    return Source(n=i, article_id=h["article_id"], chunk_id=h["chunk_id"], title=h["title"], source=h["source"],
                  published_at=h["published_at"], text=h["text"], char_start=h["char_start"],
                  superseded_by=h.get("superseded_by", []))


def _citation(i: int, h: dict) -> dict:
    return {"n": i, "article_id": h["article_id"], "chunk_id": h["chunk_id"], "title": h["title"], "url": h["url"],
            "source": h["source"], "published_at": h["published_at"], "superseded_by": h.get("superseded_by", []),
            "snippet": h["text"][:280]}


def _retrieval_info(found: dict, hits: list[dict]) -> dict:
    return {
        "embedder": found["embedder"],
        "reranker": found["reranker"],
        "hits": [{"n": i, "chunk_id": h["chunk_id"], "rrf_score": h["rrf_score"], "rerank_score": h["rerank_score"],
                  "ranks": h["ranks"]} for i, h in enumerate(hits, 1)],
        "timings_ms": found["timings_ms"],
    }


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)
