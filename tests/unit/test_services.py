"""Ingest the synthetic corpus into in-memory stores, then call retrieval and the API in-process."""
import asyncio
import json

import httpx
import pytest
from api.app import build_app as build_api
from fastapi.testclient import TestClient
from ingestion.pipeline import Indexer, prepare
from retrieval.app import Deps
from retrieval.app import build_app as build_retrieval
from retrieval.rerank import LexicalReranker

from shared.embedding import HashingEmbedder

from .fakes import FakeOpenSearch, FakeQdrant


@pytest.fixture(scope="module")
def stores(corpus):
    os_, qd = FakeOpenSearch(), FakeQdrant()
    idx, emb = Indexer(os_, qd), HashingEmbedder()
    for a in corpus:
        asyncio.run(idx.index(prepare(json.dumps(a.model_dump(mode="json")).encode(), emb, 500, 80)))
    return os_, qd


@pytest.fixture(scope="module")
def retrieval_app(stores):
    return build_retrieval(Deps(*stores, HashingEmbedder(), LexicalReranker()))


@pytest.fixture(scope="module")
def api(retrieval_app):
    transport = httpx.ASGITransport(app=retrieval_app)
    client = httpx.AsyncClient(transport=transport, base_url="http://retrieval")
    with TestClient(retrieval_app), TestClient(build_api(retrieval=client)) as c:
        yield c


def test_search_returns_fused_reranked_hits_with_supersession(retrieval_app):
    with TestClient(retrieval_app) as c:
        r = c.post("/v1/search", json={"query": "Northwind Helio merger", "k": 4})
    assert r.status_code == 200
    body = r.json()
    hits = body["hits"]
    assert len(hits) == 4 and body["embedder"] == "hashing-v1-384" and body["reranker"] == "lexical-v1"
    assert {h["article_id"] for h in hits} >= {"northwind-helio-merger-announced", "northwind-helio-merger-called-off"}
    old = next(h for h in hits if h["article_id"] == "northwind-helio-merger-announced")
    assert old["superseded_by"] == ["northwind-helio-merger-called-off"]
    assert all(set(h["ranks"]) <= {"bm25", "vector"} for h in hits)
    assert set(body["timings_ms"]) == {"embed", "search", "fuse", "rerank"}


def test_search_filters(retrieval_app):
    with TestClient(retrieval_app) as c:
        r = c.post("/v1/search", json={"query": "revenue", "k": 10, "filters": {"section": "tech"}})
    assert r.status_code == 200 and {h["section"] for h in r.json()["hits"]} == {"tech"}


def test_ask_answers_with_verbatim_citations(api, corpus):
    r = api.post("/v1/ask", json={"question": "Why did Northwind and Helio call off the merger?"},
                 headers={"x-request-id": "req-123"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["request_id"] == "req-123" and body["model"] == "mock-extractive-v1"
    by_id = {a.id: a for a in corpus}
    cited = {c["n"]: c for c in body["citations"]}
    assert body["quotes"]
    for q in body["quotes"]:
        art = by_id[cited[q["n"]]["article_id"]]
        assert art.body[q["char_start"]:q["char_end"]] == q["text"]
        assert f"[{q['n']}]" in body["answer"]
    # the superseded announcement is not what the answer quotes
    assert "northwind-helio-merger-announced" not in {c["article_id"] for c in body["citations"]}


def test_ask_validates_input(api):
    assert api.post("/v1/ask", json={"question": ""}).status_code == 422


def test_ask_returns_503_when_retrieval_is_down():
    def boom(request):
        raise httpx.ConnectError("down")

    client = httpx.AsyncClient(transport=httpx.MockTransport(boom), base_url="http://retrieval")
    with TestClient(build_api(retrieval=client)) as c:
        r = c.post("/v1/ask", json={"question": "anything at all"})
    assert r.status_code == 503
