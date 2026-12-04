"""Public API. Kong sits in front of it; it calls the retrieval service over HTTP/JSON.

POST /v1/ask        {"question": "...", "k": 5, "filters": {...}}  -> answer with citations
WS   /v1/ws/ask     send the same JSON; receive stage events, tokens, then a "final" event
GET  /v1/status     model slots, circuit breakers, cache health
"""
from __future__ import annotations

import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from api.cache import AnswerCache
from api.llm.registry import make_llm
from api.pipeline import AskInput, AskPipeline, Blocked, RetrievalDown
from api.router import ModelRouter
from shared.embedding import get_embedder

log = logging.getLogger("api")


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
    use_cache: bool = Field(default=True, description="false skips cache lookup and store (evaluation runs)")
    include_contexts: bool = Field(default=False, description="return the full source texts given to the model")


class Citation(BaseModel):
    n: int
    article_id: str
    chunk_id: str
    title: str
    url: str
    source: str
    published_at: datetime
    superseded_by: list[str] = []
    snippet: str


class QuoteOut(BaseModel):
    n: int
    chunk_id: str
    text: str
    char_start: int
    char_end: int


class AskResponse(BaseModel):
    request_id: str
    mode: str
    answer: str
    citations: list[Citation]
    quotes: list[QuoteOut]
    model: str | None
    cache: str
    preprocess: dict[str, Any]
    attempts: list[dict[str, Any]] = []
    postprocess: dict[str, Any] | None = None
    degraded_reason: str | None = None
    rejected_answer: str | None = None
    retrieval: dict[str, Any]
    contexts: list[dict[str, Any]] | None = None
    timings_ms: dict[str, float]


def router_from_env() -> ModelRouter:
    return ModelRouter(
        small=make_llm(os.getenv("SMALL_LLM", "mock:small")),
        small_fallback=make_llm(os.getenv("SMALL_LLM_FALLBACK", "none")),
        big=make_llm(os.getenv("BIG_LLM", "mock:big")),
        timeout_s=float(os.getenv("LLM_TIMEOUT_S", "90")),
        failure_threshold=int(os.getenv("BREAKER_FAILURES", "3")),
        reset_after_s=float(os.getenv("BREAKER_RESET_S", "30")),
    )


def cache_from_env() -> AnswerCache:
    url = os.getenv("REDIS_URL")
    redis = None
    if url:
        import redis.asyncio as aioredis

        redis = aioredis.from_url(url, socket_timeout=0.5, socket_connect_timeout=0.5)
    return AnswerCache(redis, ttl_s=int(os.getenv("CACHE_TTL_S", "3600")),
                       semantic_threshold=float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.95")))


def build_app(router: ModelRouter | None = None, retrieval: httpx.AsyncClient | None = None,
              cache: AnswerCache | None = None, embedder=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = retrieval or httpx.AsyncClient(
            base_url=os.getenv("RETRIEVAL_URL", "http://localhost:8001"), timeout=10.0
        )
        app.state.router = router or router_from_env()
        app.state.cache = cache or cache_from_env()
        app.state.pipeline = AskPipeline(client, app.state.router, app.state.cache, embedder or get_embedder())
        app.state.retrieval = client
        yield
        await client.aclose()

    app = FastAPI(title="articles-chatbot api", version="0.2.0", lifespan=lifespan)

    @app.exception_handler(Blocked)
    async def blocked(_: Request, e: Blocked) -> JSONResponse:
        return JSONResponse(status_code=400, content={"error": "blocked", "reason": "prompt_injection",
                                                      "rules": e.rules})

    @app.exception_handler(RetrievalDown)
    async def retrieval_down(_: Request, e: RetrievalDown) -> JSONResponse:
        return JSONResponse(status_code=503, content={"error": "retrieval_unavailable"})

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

    @app.get("/v1/status")
    async def status() -> dict[str, Any]:
        return {"models": app.state.router.status(),
                "cache": {"enabled": app.state.cache.r is not None, "errors": app.state.cache.errors}}

    @app.post("/v1/ask", response_model=AskResponse, response_model_exclude_none=True)
    async def ask(req: AskRequest, request: Request) -> dict:
        # Kong's correlation-id plugin sets this header; fall back for direct calls.
        rid = request.headers.get("x-request-id") or str(uuid.uuid4())
        inp = AskInput(req.question, req.k, req.filters.model_dump(mode="json", exclude_none=True), rid,
                       req.use_cache, req.include_contexts)
        return await app.state.pipeline.run(inp)

    @app.websocket("/v1/ws/ask")
    async def ws_ask(ws: WebSocket) -> None:
        await ws.accept()
        rid = ws.headers.get("x-request-id") or str(uuid.uuid4())

        async def emit(event: dict) -> None:
            await ws.send_json(event)

        try:
            while True:
                try:
                    req = AskRequest.model_validate(await ws.receive_json())
                except ValidationError as e:
                    await ws.send_json({"type": "error", "error": "invalid_request", "detail": e.errors()[:3]})
                    continue
                inp = AskInput(req.question, req.k, req.filters.model_dump(mode="json", exclude_none=True), rid,
                       req.use_cache, req.include_contexts)
                try:
                    out = await app.state.pipeline.run(inp, emit, stream_tokens=True)
                    final = AskResponse.model_validate(out).model_dump(mode="json", exclude_none=True)
                    await ws.send_json({"type": "final", **final})
                except Blocked as e:
                    await ws.send_json({"type": "error", "error": "blocked", "reason": "prompt_injection",
                                        "rules": e.rules})
                except RetrievalDown:
                    await ws.send_json({"type": "error", "error": "retrieval_unavailable"})
                rid = str(uuid.uuid4())
        except WebSocketDisconnect:
            return

    return app


app = build_app()
