"""Permissions: who sees restricted articles, and every way they could leak."""
import asyncio

import fakeredis
import pytest
from fastapi.testclient import TestClient

from api.access import groups_for

READER = {"x-consumer-username": "analyst"}
OUTSIDER = {"x-consumer-username": "ci"}
SECRET = "quanta-x9-pricing-subscribers"
QUESTION = "What is the codename on the Quanta price sheet?"


def test_unknown_consumers_get_public_only():
    assert groups_for(None) == groups_for("stranger") == ["public"]
    assert groups_for("analyst") == ["public", "subscribers"]


def test_retrieval_filters_and_fails_closed(retrieval_app):
    with TestClient(retrieval_app) as c:
        def ids(**body):
            out = c.post("/v1/search", json={"query": "Quanta X9 price Bluefinch", "k": 20, **body}).json()
            return {h["article_id"] for h in out["hits"]} | {x.split("#")[0] for x in out["candidates"]}
        assert SECRET in ids(access=["public", "subscribers"])
        assert SECRET not in ids(access=["public"]) and SECRET not in ids()


def test_answer_cached_for_a_reader_is_not_served_to_others(api):
    q = {"question": QUESTION}
    assert SECRET in api.post("/v1/ask", json=q, headers=READER).text
    assert api.post("/v1/ask", json=q, headers=READER).json()["cache"] == "exact"
    other = api.post("/v1/ask", json=q, headers=OUTSIDER)
    assert other.json()["cache"] == "miss" and "Bluefinch" not in other.text and SECRET not in other.text


def test_a_restricted_correction_is_not_revealed(stores):
    os_, _ = stores
    chunk = next(d for d in os_.docs.values() if d["article_id"] == SECRET)
    os_.docs["tmp#0"] = {**chunk, "article_id": "tmp", "supersedes": ["quanta-chips-x9-launch"]}
    try:
        assert asyncio.run(os_.superseded_by(["quanta-chips-x9-launch"], ["public"])) == {}
        assert asyncio.run(os_.superseded_by(["quanta-chips-x9-launch"], ["subscribers"]))
    finally:
        del os_.docs["tmp#0"]


@pytest.mark.parametrize("headers, code", [(READER, 200), (OUTSIDER, 404), ({}, 404)])
def test_research_jobs_belong_to_their_creator(make_api, headers, code):
    from api.events import MemoryBus
    from api.research.jobs import JobStore

    with TestClient(make_api(bus=MemoryBus(), jobs=JobStore(fakeredis.FakeAsyncRedis()))) as c:
        job = c.post("/v1/research", json={"topic": "Quanta pricing"}, headers=READER).json()
        assert c.get(job["status_url"], headers=headers).status_code == code
