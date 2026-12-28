"""Public API. Kong sits in front of it; it calls the retrieval service over HTTP/JSON.

POST /v1/ask             {"question": "...", "k": 5, "filters": {...}}  -> answer with citations
WS   /v1/ws/ask          send the same JSON; receive stage events, tokens, then a "final" event
POST /v1/research        {"topic": "..."} -> 202 + job id; a worker runs the multi-agent workflow
GET  /v1/research/{id}   job status, progress steps and, when done, the brief
POST /v1/feedback        {"request_id": "...", "rating": 1|-1, "comment": "..."} -> Kafka
POST /v1/escalate        {"request_id": "...", "reason": "..."} -> Kafka, for a person to answer
GET  /v1/status          model slots, circuit breakers, cache and event health
GET  /metrics            Prometheus
"""
from __future__ import annotations

import logging
import os
import random
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app
from pydantic import BaseModel, Field, ValidationError

from api.access import consumer_of, groups_for
from api.cache import AnswerCache
from api.events import (
    TOPIC_ESCALATIONS, TOPIC_FEEDBACK, TOPIC_RESEARCH, TOPIC_SAMPLES, TOPIC_TRACES, KafkaBus, MemoryBus,
)
from api.llm.registry import make_llm
from api.observability import (
    ASK_BLOCKED, ASK_FINISHED, ASK_TIMEOUTS, ESCALATIONS, EVENTS_DROPPED, FEEDBACK, PII_REDACTED, REPHRASED,
    SESSION_QUESTIONS, observe_ask, setup_logging, trace_event, watch_breakers,
)
from api.pipeline import AskInput, AskPipeline, Blocked, RetrievalDown
from api.research.jobs import JobStore
from api.router import ModelRouter
from api.sessions import RephraseTracker
from api.tracing import Tracing
from shared.embedding import get_embedder
from shared.pii import scrub_pii

log = logging.getLogger("api")


class Filters(BaseModel):
    """Optional metadata filters passed through to the retrieval service."""
    section: str | None = None
    source: str | None = None
    tags: list[str] | None = None
    language: str | None = None
    published_after: datetime | None = None


class AskRequest(BaseModel):
    """Body of POST /v1/ask, and of each WebSocket message."""
    question: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    filters: Filters = Field(default_factory=Filters)
    use_cache: bool = Field(default=True, description="false skips cache lookup and store (evaluation runs)")
    include_contexts: bool = Field(default=False, description="return the source texts given to the model, and the "
                                                              "candidates before the reranker")
    session_id: str | None = Field(default=None, max_length=100,
                                   description="same value for one conversation; lets us measure rephrased questions")


class ResearchRequest(BaseModel):
    """Body of POST /v1/research."""
    topic: str = Field(min_length=3, max_length=500)
    max_subquestions: int = Field(default=4, ge=1, le=8)
    filters: Filters = Field(default_factory=Filters)


class FeedbackRequest(BaseModel):
    """Body of POST /v1/feedback: a rating for an earlier answer, joined by its request id."""
    request_id: str = Field(min_length=1, max_length=100)
    rating: int = Field(ge=-1, le=1, description="1 helpful, -1 not helpful, 0 neutral")
    comment: str | None = Field(default=None, max_length=2000)


class EscalateRequest(BaseModel):
    """Body of POST /v1/escalate: the user wants a person to look at an answer."""
    request_id: str = Field(min_length=1, max_length=100)
    reason: str | None = Field(default=None, max_length=2000)


class Citation(BaseModel):
    """A source the answer cites, with a short snippet. ``superseded_by`` lists newer articles that
    correct it.
    """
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
    """A verified verbatim quote, with its offsets in the full article body."""
    n: int
    chunk_id: str
    text: str
    char_start: int
    char_end: int


class AskResponse(BaseModel):
    """Everything the API returns for one question: the answer, its evidence, and how it was
    produced.
    """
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
    usage: dict[str, Any] | None = None
    rephrased: bool | None = None
    timings_ms: dict[str, float]


def _ask_input(req: AskRequest, request_id: str, consumer: str | None, default_session: str | None = None) -> AskInput:
    """Combine what the client asked for with who the gateway says the client is."""
    return AskInput(req.question, req.k, req.filters.model_dump(mode="json", exclude_none=True), request_id,
                    req.use_cache, req.include_contexts, groups_for(consumer), consumer,
                    req.session_id or default_session)


def _scrub_free_text(text: str | None) -> str | None:
    """Remove personal data from a comment before it is stored anywhere."""
    if not text:
        return text
    clean, kinds = scrub_pii(text)
    for kind in kinds:
        PII_REDACTED.labels("feedback", kind).inc()
    return clean


def router_from_env() -> ModelRouter:
    """Build the model router from SMALL_LLM, SMALL_LLM_FALLBACK, BIG_LLM and the timeout and
    breaker settings.
    """
    return ModelRouter(
        small=make_llm(os.getenv("SMALL_LLM", "mock:small")),
        small_fallback=make_llm(os.getenv("SMALL_LLM_FALLBACK", "none")),
        big=make_llm(os.getenv("BIG_LLM", "mock:big")),
        timeout_s=float(os.getenv("LLM_TIMEOUT_S", "90")),
        failure_threshold=int(os.getenv("BREAKER_FAILURES", "3")),
        reset_after_s=float(os.getenv("BREAKER_RESET_S", "30")),
    )


def redis_from_env():
    """Redis client from REDIS_URL, or None. Short timeouts so a slow Redis cannot slow down
    requests.
    """
    url = os.getenv("REDIS_URL")
    if not url:
        return None
    import redis.asyncio as aioredis

    return aioredis.from_url(url, socket_timeout=0.5, socket_connect_timeout=0.5)


def cache_from_env(redis) -> AnswerCache:
    """Answer cache with TTL and semantic threshold from env vars. Works with redis=None (cache
    off).
    """
    return AnswerCache(redis, ttl_s=int(os.getenv("CACHE_TTL_S", "3600")),
                       semantic_threshold=float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.95")))


def bus_from_env():
    """Kafka event bus if KAFKA_BOOTSTRAP is set, otherwise an in-memory bus so the API runs without
    Kafka.
    """
    bootstrap = os.getenv("KAFKA_BOOTSTRAP")
    return KafkaBus(bootstrap) if bootstrap else MemoryBus()


def build_app(router: ModelRouter | None = None, retrieval: httpx.AsyncClient | None = None,
              cache: AnswerCache | None = None, embedder=None, bus=None, jobs: JobStore | None = None,
              tracing: Tracing | None = None, rephrases: RephraseTracker | None = None) -> FastAPI:
    """Create the API app. Every dependency can be passed in, which is how unit tests run the full
    API with fakes; anything left as None is built from env vars at start-up.
    """
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if os.getenv("LOG_FORMAT", "json") == "json" and router is None:
            setup_logging()
        client = retrieval or httpx.AsyncClient(
            base_url=os.getenv("RETRIEVAL_URL", "http://localhost:8001"), timeout=10.0
        )
        # Only connect to Redis when something still needs it (tests usually pass both in).
        redis = None if cache is not None and jobs is not None else redis_from_env()
        app.state.router = router or router_from_env()
        app.state.cache = cache or cache_from_env(redis)
        app.state.bus = bus or bus_from_env()
        app.state.jobs = jobs or (JobStore(redis) if redis else None)
        app.state.tracing = tracing or Tracing.from_env()
        app.state.pipeline = AskPipeline(client, app.state.router, app.state.cache, embedder or get_embedder(),
                                         rephrases or RephraseTracker(redis))
        app.state.sample_rate = float(os.getenv("JUDGE_SAMPLE_RATE", "0"))
        watch_breakers(app.state.router)
        app.state.retrieval = client
        yield
        await client.aclose()
        await app.state.bus.close()
        await app.state.tracing.close()

    app = FastAPI(title="articles-chatbot api", version="0.5.0", lifespan=lifespan)
    app.mount("/metrics", make_asgi_app())

    # Shared by REST and WebSocket: run the pipeline, then record metrics, the trace and user signals.
    async def run_ask(inp: AskInput, emit=None, stream_tokens: bool = False) -> dict:
        try:
            out = await (app.state.pipeline.run(inp, emit, stream_tokens) if emit
                         else app.state.pipeline.run(inp))
        except Blocked:
            ASK_BLOCKED.inc()
            ASK_FINISHED.labels("blocked").inc()
            raise
        except WebSocketDisconnect:
            raise  # the user left; that is not a failure of ours
        except Exception as e:
            ASK_FINISHED.labels("error").inc()
            if isinstance(e.__cause__, httpx.TimeoutException):
                ASK_TIMEOUTS.inc()
            raise
        observe_ask(out, inp.use_cache)
        question = scrub_pii(inp.question)[0]
        app.state.tracing.record_ask(out, question, inp.consumer, inp.session_id)
        app.state.tracing.score(out["request_id"], "no_answer", float(out["mode"] != "generated"))
        if out["rephrased"] is not None:
            SESSION_QUESTIONS.inc()
            REPHRASED.inc(int(out["rephrased"]))
            app.state.tracing.score(out["request_id"], "rephrased", float(out["rephrased"]))
        await app.state.bus.publish_nowait(TOPIC_TRACES, out["request_id"], trace_event(out))
        # The online judge needs the texts, so samples are a separate, opt-in topic.
        if out["mode"] == "generated" and random.random() < app.state.sample_rate:
            await app.state.bus.publish_nowait(TOPIC_SAMPLES, out["request_id"], {
                "request_id": out["request_id"], "question": question, "answer": out["answer"],
                "contexts": [c["text"] for c in out["contexts"]]})
        if not inp.include_contexts:  # debugging detail, only on request
            out = {k: v for k, v in out.items() if k != "contexts"}
            out["retrieval"] = {k: v for k, v in out["retrieval"].items() if k != "candidates"}
        EVENTS_DROPPED.set(app.state.bus.dropped)
        return out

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
                "cache": {"enabled": app.state.cache.r is not None, "errors": app.state.cache.errors},
                "events": {"dropped": app.state.bus.dropped},
                "research": {"enabled": app.state.jobs is not None}}

    @app.post("/v1/ask", response_model=AskResponse, response_model_exclude_none=True)
    async def ask(req: AskRequest, request: Request) -> dict:
        # Kong's correlation-id plugin sets this header; fall back for direct calls.
        rid = request.headers.get("x-request-id") or str(uuid.uuid4())
        return await run_ask(_ask_input(req, rid, consumer_of(request.headers)))

    # 202 Accepted: the job is only queued here. The research worker picks it up from Kafka and the
    # client polls GET /v1/research/{id} for progress and the result.
    @app.post("/v1/research", status_code=202)
    async def research(req: ResearchRequest, request: Request) -> dict:
        if app.state.jobs is None:
            raise HTTPException(503, "research jobs need Redis")
        params = req.model_dump(mode="json", exclude_none=True)
        params["topic"], kinds = scrub_pii(req.topic)  # stored in Redis: scrub before saving
        for kind in kinds:
            PII_REDACTED.labels("research", kind).inc()
        job = await app.state.jobs.create(params, consumer_of(request.headers))
        try:
            await app.state.bus.publish(TOPIC_RESEARCH, job["job_id"], {"job_id": job["job_id"]})
        except Exception as e:  # noqa: BLE001
            await app.state.jobs.update(job["job_id"], status="failed", error="could not enqueue")
            raise HTTPException(503, "job queue unavailable") from e
        return {"job_id": job["job_id"], "status": "queued", "status_url": f"/v1/research/{job['job_id']}"}

    @app.get("/v1/research/{job_id}")
    async def research_status(job_id: str, request: Request) -> dict:
        job = await app.state.jobs.get(job_id) if app.state.jobs else None
        # A job belongs to the consumer who created it; others get the same 404 as for an unknown id.
        if job is None or job.get("consumer") != consumer_of(request.headers):
            raise HTTPException(404, "unknown or expired job")
        return job

    @app.post("/v1/feedback", status_code=202)
    async def feedback(req: FeedbackRequest) -> dict:
        comment = _scrub_free_text(req.comment)
        try:
            await app.state.bus.publish(TOPIC_FEEDBACK, req.request_id, {**req.model_dump(), "comment": comment})
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, "feedback queue unavailable") from e
        FEEDBACK.labels({1: "up", -1: "down"}.get(req.rating, "neutral")).inc()
        if req.rating:
            app.state.tracing.score(req.request_id, "thumbs_up", float(req.rating == 1), comment)
        return {"status": "accepted"}

    @app.post("/v1/escalate", status_code=202)
    async def escalate(req: EscalateRequest) -> dict:
        reason = _scrub_free_text(req.reason)
        try:
            await app.state.bus.publish(TOPIC_ESCALATIONS, req.request_id,
                                        {"request_id": req.request_id, "reason": reason})
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, "escalation queue unavailable") from e
        ESCALATIONS.inc()
        app.state.tracing.score(req.request_id, "escalated", 1.0, reason)
        return {"status": "accepted"}

    # One WebSocket connection can ask many questions in a row; each gets stage, token and final events.
    @app.websocket("/v1/ws/ask")
    async def ws_ask(ws: WebSocket) -> None:
        await ws.accept()
        connection_id = str(uuid.uuid4())  # one connection is one conversation unless the client says otherwise
        rid = ws.headers.get("x-request-id") or connection_id

        async def emit(event: dict) -> None:
            await ws.send_json(event)

        try:
            while True:
                try:
                    req = AskRequest.model_validate(await ws.receive_json())
                except ValidationError as e:
                    await ws.send_json({"type": "error", "error": "invalid_request", "detail": e.errors()[:3]})
                    continue
                inp = _ask_input(req, rid, consumer_of(ws.headers), default_session=connection_id)
                try:
                    out = await run_ask(inp, emit, stream_tokens=True)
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
