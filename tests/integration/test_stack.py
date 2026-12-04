"""End-to-end checks against the running Compose stack, through Kong.

    make up && make ingest && make test-integration

Skipped unless INTEGRATION=1. GATEWAY_URL defaults to http://localhost:8000.
"""
from __future__ import annotations

import os
import time

import httpx
import pytest

pytestmark = pytest.mark.skipif(os.getenv("INTEGRATION") != "1", reason="set INTEGRATION=1 with the stack running")

GATEWAY = os.getenv("GATEWAY_URL", "http://localhost:8000")
CI_KEY = {"apikey": "ci-key"}
DEMO_KEY = {"apikey": "demo-key"}


def _indexed(c: httpx.Client, article) -> bool:
    r = c.post("/v1/ask", json={"question": article.title, "k": 10}, headers=CI_KEY)
    return r.status_code == 200 and any(h["chunk_id"].startswith(article.id + "#") for h in r.json()["retrieval"]["hits"])


@pytest.fixture(scope="module")
def client(corpus):
    with httpx.Client(base_url=GATEWAY, timeout=15.0) as c:
        # Ingestion is asynchronous: wait until every article can be found by its title.
        pending = list(corpus)
        deadline = time.time() + 180
        while pending:
            pending = [a for a in pending if not _indexed(c, a)]
            if pending and time.time() > deadline:
                pytest.fail(f"not indexed after 180s: {[a.id for a in pending]}")
            if pending:
                time.sleep(2)
        yield c


def test_requires_api_key(client):
    assert client.post("/v1/ask", json={"question": "anything"}).status_code == 401


def test_ask_returns_verbatim_quotes(client, corpus):
    r = client.post("/v1/ask", json={"question": "How much memory does the Quanta X9 have?"}, headers=CI_KEY)
    assert r.status_code == 200
    body = r.json()
    assert r.headers.get("x-request-id") and body["request_id"] == r.headers["x-request-id"]
    by_id = {a.id: a for a in corpus}
    cites = {c["n"]: c for c in body["citations"]}
    assert cites and body["citations"][0]["article_id"] == "quanta-chips-x9-launch"
    for q in body["quotes"]:
        assert by_id[cites[q["n"]]["article_id"]].body[q["char_start"]:q["char_end"]] == q["text"]


@pytest.mark.parametrize("question, new, old", [
    ("What was Acme third-quarter revenue?", "acme-q3-2026-restatement", "example-acme-q3-2026"),
    ("Is Northwind buying Helio Logistics?", "northwind-helio-merger-called-off", "northwind-helio-merger-announced"),
    ("What did the Bank of Veloria do with rates in November?", "veloria-rate-cut-nov-2026", "veloria-rates-preview-nov-2026"),
])
def test_answers_prefer_the_superseding_article(client, question, new, old):
    body = client.post("/v1/ask", json={"question": question, "k": 6}, headers=CI_KEY).json()
    cited = {c["article_id"] for c in body["citations"]}
    assert new in cited and old not in cited, body["answer"]


def test_filters_reach_both_stores(client):
    body = client.post("/v1/ask", json={"question": "delay", "filters": {"section": "energy"}}, headers=CI_KEY).json()
    assert {c["article_id"] for c in body["citations"]} <= {"solent-offshore-wind-delay"}


def test_rate_limit_returns_429(client):
    # demo consumer: 5 requests per second
    codes = [client.post("/v1/ask", json={"question": "Vexa recall"}, headers=DEMO_KEY).status_code for _ in range(12)]
    assert 429 in codes, codes
    limited = client.post("/v1/ask", json={"question": "Vexa recall"}, headers=DEMO_KEY)
    if limited.status_code == 429:
        assert "retry-after" in {h.lower() for h in limited.headers}
