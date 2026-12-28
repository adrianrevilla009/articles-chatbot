"""The synthetic corpus ingested into in-memory stores, with retrieval and the API running in-process."""
import asyncio
import json

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

from api.app import build_app as build_api
from api.cache import AnswerCache
from api.llm.mock import MockLLM
from api.router import ModelRouter
from ingestion.pipeline import Indexer, prepare
from retrieval.app import Deps
from retrieval.app import build_app as build_retrieval
from retrieval.rerank import LexicalReranker
from shared.embedding import HashingEmbedder

from .fakes import FakeOpenSearch, FakeQdrant


@pytest.fixture(scope="session")
def stores(corpus):
    os_, qd = FakeOpenSearch(), FakeQdrant()
    idx, emb = Indexer(os_, qd), HashingEmbedder()
    for a in corpus:
        asyncio.run(idx.index(prepare(json.dumps(a.model_dump(mode="json")).encode(), emb, 500, 80)))
    return os_, qd


@pytest.fixture(scope="session")
def retrieval_app(stores):
    app = build_retrieval(Deps(*stores, HashingEmbedder(), LexicalReranker()))
    with TestClient(app):  # keep its lifespan running for every test in the session
        yield app


@pytest.fixture(scope="session")
def make_api(retrieval_app):
    """Factory for an API app wired to the in-process retrieval service."""
    def make(small=None, big=None, redis=None, router=None, **kwargs):
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=retrieval_app), base_url="http://retrieval")
        return build_api(router=router or ModelRouter(small or MockLLM("small"), None, big or MockLLM("big")),
                         retrieval=client, cache=AnswerCache(redis), embedder=HashingEmbedder(), **kwargs)
    return make


@pytest.fixture()
def api(make_api):
    with TestClient(make_api(redis=fakeredis.FakeAsyncRedis())) as c:
        yield c
