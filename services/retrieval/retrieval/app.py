"""Retrieval service: BM25 (OpenSearch) + vectors (Qdrant) -> RRF -> rerank.

POST /v1/search {"query": "...", "k": 5, "filters": {"section": "markets"}}
"""
from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

from fastapi import FastAPI, HTTPException
from prometheus_client import Histogram, make_asgi_app
from pydantic import BaseModel, Field

from retrieval.fusion import RRF_K, rrf
from retrieval.rerank import Reranker, get_reranker
from shared.embedding import Embedder, get_embedder
from shared.stores import OpenSearchStore, QdrantStore


SEARCH_STAGE_SECONDS = Histogram("search_stage_seconds", "Time per retrieval stage", ["stage"],
                                 buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))


class Filters(BaseModel):
    """Optional metadata filters, applied inside both stores before ranking."""
    section: str | None = None
    source: str | None = None
    tags: list[str] | None = None
    language: str | None = None
    published_after: datetime | None = None


class SearchRequest(BaseModel):
    """Body of POST /v1/search."""
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=50)
    candidates: int = Field(default=20, ge=1, le=200, description="hits taken from each store before fusion")
    filters: Filters = Field(default_factory=Filters)
    # Reader groups, decided by the API from the authenticated consumer. Not part of `filters`, which
    # end users control. The default fails closed: a caller that forgets it sees public articles only.
    access: list[str] = Field(default_factory=lambda: ["public"], min_length=1)


class Hit(BaseModel):
    """One ranked chunk with its metadata, its scores, and its rank in each store (useful to see why
    it was chosen).
    """
    chunk_id: str
    article_id: str
    text: str
    char_start: int
    char_end: int
    title: str
    url: str
    source: str
    published_at: datetime
    updated_at: datetime | None = None
    license: str
    language: str = "en"
    authors: list[str] = []
    section: str | None = None
    tags: list[str] = []
    supersedes: list[str] = []
    superseded_by: list[str] = []
    rrf_score: float
    rerank_score: float
    ranks: dict[str, int]


class SearchResponse(BaseModel):
    """Ranked hits plus which embedder and reranker produced them and how long each stage took."""
    hits: list[Hit]
    candidates: list[str] = Field(description="chunk ids after fusion and before the reranker, best first")
    embedder: str
    reranker: str
    timings_ms: dict[str, float]


class Deps:
    """Everything the search endpoint needs. Passed in by tests, built from env vars otherwise."""
    def __init__(self, os_store: OpenSearchStore, qd_store: QdrantStore, embedder: Embedder, reranker: Reranker):
        self.os, self.qd, self.embedder, self.reranker = os_store, qd_store, embedder, reranker


def build_app(deps: Deps | None = None) -> FastAPI:
    """Create the FastAPI app. With ``deps=None`` the stores, embedder and reranker are built from
    env vars at start-up.
    """
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if deps is None:
            index = os.getenv("INDEX_NAME", "chunks")
            app.state.deps = Deps(
                OpenSearchStore(os.getenv("OPENSEARCH_URL", "http://localhost:9200"), index),
                QdrantStore(os.getenv("QDRANT_URL", "http://localhost:6333"), index),
                get_embedder(),
                get_reranker(),
            )
        else:
            app.state.deps = deps
        yield

    app = FastAPI(title="retrieval", version="0.1.0", lifespan=lifespan)
    app.mount("/metrics", make_asgi_app())

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        d: Deps = app.state.deps
        os_ok, qd_ok = await asyncio.gather(d.os.ping(), d.qd.ping())
        if not (os_ok and qd_ok):
            raise HTTPException(503, {"opensearch": os_ok, "qdrant": qd_ok})
        return {"status": "ok", "opensearch": os_ok, "qdrant": qd_ok}

    @app.post("/v1/search", response_model=SearchResponse)
    async def search(req: SearchRequest) -> SearchResponse:
        d: Deps = app.state.deps
        # The permission filter runs inside both stores, before ranking: a restricted chunk is never a
        # candidate, so no later stage can leak it.
        filters = {**req.filters.model_dump(mode="json", exclude_none=True), "access": req.access}
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        # Embedding can be CPU-heavy or a blocking HTTP call, so run it in a thread and keep the
        # event loop free for other requests.
        vector = (await asyncio.to_thread(d.embedder.embed, [req.query], "query"))[0]
        t["embed"] = _ms(t0)

        t0 = time.perf_counter()
        try:
            # Both stores are queried at the same time; latency is the slower of the two, not the sum.
            bm25, dense = await asyncio.gather(
                d.os.search(req.query, req.candidates, filters),
                d.qd.search(vector, req.candidates, filters),
            )
        except Exception as e:  # store down or index missing
            raise HTTPException(503, f"search backend error: {e}") from e
        t["search"] = _ms(t0)

        t0 = time.perf_counter()
        # Up to 2 x candidates hits come back (fewer when both stores agree); keep the best by RRF.
        fused = rrf({"bm25": bm25, "vector": dense}, k=RRF_K)[: req.candidates]
        t["fuse"] = _ms(t0)

        t0 = time.perf_counter()
        ranked = d.reranker.rerank(req.query, fused)[: req.k]
        t["rerank"] = _ms(t0)

        for stage, ms in t.items():
            SEARCH_STAGE_SECONDS.labels(stage).observe(ms / 1000)
        # Tell the caller which of these articles were corrected by newer ones. Old articles are kept
        # in the results on purpose: the model is told to prefer the newer one.
        sup = await d.os.superseded_by(sorted({h["article_id"] for h in ranked}), req.access)
        hits = [Hit(**h, superseded_by=sup.get(h["article_id"], [])) for h in ranked]
        return SearchResponse(hits=hits, candidates=[h["chunk_id"] for h in fused], embedder=d.embedder.name, reranker=d.reranker.name, timings_ms=t)

    return app


def _ms(t0: float) -> float:
    """Milliseconds since ``t0``, rounded for the response."""
    return round((time.perf_counter() - t0) * 1000, 2)


app = build_app()
