"""Public API. Kong sits in front of it; it calls the retrieval service over HTTP/JSON.

POST /v1/ask {"question": "...", "k": 5, "filters": {...}}

Phase 1 flow: retrieve -> generate (mock LLM) -> respond with citations.
Phase 2 inserts preprocess, cache, model routing and postprocess around these steps.
"""
from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from api.llm import LLM, Source, get_llm


class Filters(BaseModel):
    section: str | None = None
    source: str | None = None
    tags: list[str] | None = None
    language: str | None = None
    published_after: datetime | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    filters: Filters = Field(default_factory=Filters)


class Citation(BaseModel):
    n: int
    article_id: str
    chunk_id: str
    title: str
    url: str
    source: str
    published_at: datetime
    superseded_by: list[str] = []


class QuoteOut(BaseModel):
    n: int
    chunk_id: str
    text: str
    char_start: int
    char_end: int


class AskResponse(BaseModel):
    request_id: str
    answer: str
    citations: list[Citation]
    quotes: list[QuoteOut]
    model: str
    retrieval: dict[str, Any]
    timings_ms: dict[str, float]


def build_app(llm: LLM | None = None, retrieval: httpx.AsyncClient | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.llm = llm or get_llm()
        app.state.retrieval = retrieval or httpx.AsyncClient(
            base_url=os.getenv("RETRIEVAL_URL", "http://localhost:8001"), timeout=10.0
        )
        yield
        await app.state.retrieval.aclose()

    app = FastAPI(title="articles-chatbot api", version="0.1.0", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, Any]:
        try:
            r = await app.state.retrieval.get("/healthz")
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise HTTPException(503, f"retrieval not ready: {e}") from e
        return {"status": "ok", "retrieval": r.json()}

    @app.post("/v1/ask", response_model=AskResponse)
    async def ask(req: AskRequest, request: Request) -> AskResponse:
        # Kong's correlation-id plugin sets this header; fall back for direct calls.
        rid = request.headers.get("x-request-id") or str(uuid.uuid4())
        t: dict[str, float] = {}

        t0 = time.perf_counter()
        try:
            r = await app.state.retrieval.post(
                "/v1/search",
                json={"query": req.question, "k": req.k, "filters": req.filters.model_dump(mode="json", exclude_none=True)},
                headers={"x-request-id": rid},
            )
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise HTTPException(503, "retrieval unavailable") from e
        found = r.json()
        t["retrieve"] = _ms(t0)

        hits = found["hits"]
        sources = [
            Source(
                n=i,
                article_id=h["article_id"],
                chunk_id=h["chunk_id"],
                title=h["title"],
                source=h["source"],
                published_at=h["published_at"],
                text=h["text"],
                char_start=h["char_start"],
                superseded_by=h.get("superseded_by", []),
            )
            for i, h in enumerate(hits, 1)
        ]

        t0 = time.perf_counter()
        gen = await app.state.llm.generate(req.question, sources)
        t["generate"] = _ms(t0)

        cited = {q.n for q in gen.quotes}
        citations = [
            Citation(
                n=i,
                article_id=h["article_id"],
                chunk_id=h["chunk_id"],
                title=h["title"],
                url=h["url"],
                source=h["source"],
                published_at=h["published_at"],
                superseded_by=h.get("superseded_by", []),
            )
            for i, h in enumerate(hits, 1)
            if i in cited
        ]
        return AskResponse(
            request_id=rid,
            answer=gen.text,
            citations=citations,
            quotes=[QuoteOut(**q.__dict__) for q in gen.quotes],
            model=gen.model,
            retrieval={
                "embedder": found["embedder"],
                "reranker": found["reranker"],
                "hits": [{"n": i, "chunk_id": h["chunk_id"], "rrf_score": h["rrf_score"],
                          "rerank_score": h["rerank_score"], "ranks": h["ranks"]} for i, h in enumerate(hits, 1)],
                "timings_ms": found["timings_ms"],
            },
            timings_ms=t,
        )

    return app


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


app = build_app()
