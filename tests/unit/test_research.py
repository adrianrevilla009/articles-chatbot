import asyncio

import fakeredis
import httpx
from fastapi.testclient import TestClient

from api.app import build_app
from api.cache import AnswerCache
from api.events import MemoryBus
from api.llm.base import Generation
from api.llm.mock import MockLLM
from api.research.jobs import JobStore
from api.research.worker import handle
from api.research.workflow import Critic, Finding, Planner, ResearchWorkflow, _parse_list
from api.router import ModelRouter
from shared.embedding import HashingEmbedder

TEXT_NEW = "Northwind and Helio called off their merger after the regulator said it would block the deal."
TEXT_OLD = "Northwind Freight agreed to acquire Helio Logistics for 2.1 billion dollars."


def citation(n, aid, sup=()):
    return {"n": n, "article_id": aid, "chunk_id": f"{aid}#0", "title": aid, "url": "u", "source": "Wire",
            "published_at": "2026-10-02T00:00:00Z", "superseded_by": list(sup), "snippet": ""}


async def fake_ask(question, filters):
    if "football" in question:
        return {"mode": "abstained", "answer": "I could not find this.", "citations": []}
    if "agreed" in question or "announce" in question:
        return {"mode": "generated", "answer": f'"{TEXT_OLD}" [1]',
                "citations": [citation(1, "announced", ["called-off"])],
                "contexts": [{"chunk_id": "announced#0", "text": TEXT_OLD, "char_start": 0}]}
    return {"mode": "generated", "answer": f'"{TEXT_NEW}" [1]', "citations": [citation(1, "called-off")],
            "contexts": [{"chunk_id": "called-off#0", "text": TEXT_NEW, "char_start": 0}]}


async def fake_search(query, k, filters):
    return [{"title": "Northwind and Helio abandon merger"}, {"title": "Northwind and Helio abandon merger"},
            {"title": "Northwind agreed to buy Helio"}]


def test_parse_planner_output():
    assert _parse_list('Sure: ["a?", "b?"]') == ["a?", "b?"]
    assert _parse_list("no json here") == [] and _parse_list("[1, 2]") == []


def test_heuristic_planner_when_the_model_cannot_plan():
    router = ModelRouter(MockLLM(), None, MockLLM("big"))
    qs, planner = asyncio.run(Planner(router, fake_search).plan("Northwind Helio deal", 3, {}))
    assert planner == "heuristic"
    assert qs == ["Northwind Helio deal", 'What does the article "Northwind and Helio abandon merger" report?',
                  'What does the article "Northwind agreed to buy Helio" report?']


class PlanningLLM(MockLLM):
    async def complete(self, system, user):
        return Generation('["Why was the deal called off?", "What was agreed?"]', "planner-llm")


def test_llm_planner_is_used_when_it_answers():
    router = ModelRouter(MockLLM(), None, PlanningLLM("big"))
    qs, planner = asyncio.run(Planner(router, fake_search).plan("deal", 4, {}))
    assert planner == "planner-llm" and qs == ["Why was the deal called off?", "What was agreed?"]


def test_critic_rejects_and_flags():
    fs = [Finding("q1", asyncio.run(fake_ask("why called off", {}))),
          Finding("q2", asyncio.run(fake_ask("what was agreed", {}))),
          Finding("q3", asyncio.run(fake_ask("football", {})))]
    notes = Critic().review(fs)
    assert [f.accepted for f in fs] == [True, True, False]
    assert "announced is corrected by called-off, which is also cited" in fs[1].notes
    assert fs[2].notes == ["rejected: mode abstained"] and len(notes) == 1


def test_workflow_end_to_end_with_mock_models():
    router = ModelRouter(MockLLM(), None, MockLLM("big"))
    steps = []

    async def progress(stage, data):
        steps.append(stage)

    out = asyncio.run(ResearchWorkflow(router, fake_ask, fake_search).run("Northwind Helio deal", 3, {}, progress))
    assert steps[0] == "planned" and steps[-2:] == ["reviewed", "written"] and steps.count("researched") == 3
    assert out["writer"] in ("mock-extractive-v1:big", "deterministic")
    assert {s["article_id"] for s in out["sources"]} == {"called-off", "announced"}
    assert [s["n"] for s in out["sources"]] == [1, 2]


def test_writer_falls_back_to_deterministic_brief_when_models_fail():
    router = ModelRouter(MockLLM(fail=True), None, MockLLM("big", fail=True))
    out = asyncio.run(ResearchWorkflow(router, fake_ask, fake_search).run("Northwind Helio deal", 3, {}))
    assert out["writer"] == "deterministic" and out["planner"] == "heuristic"
    assert "[2]" in out["summary"]  # the second source was renumbered from its local [1]


def test_job_api_queue_and_worker():
    redis = fakeredis.FakeAsyncRedis()
    bus, jobs = MemoryBus(), JobStore(redis)
    app = build_app(router=ModelRouter(MockLLM(), None, MockLLM("big")),
                    retrieval=httpx.AsyncClient(base_url="http://unused"), cache=AnswerCache(None),
                    embedder=HashingEmbedder(), bus=bus, jobs=jobs)
    with TestClient(app) as c:
        r = c.post("/v1/research", json={"topic": "Northwind Helio deal", "max_subquestions": 2})
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        assert bus.events[0][0] == "research.jobs" and bus.events[0][2] == {"job_id": job_id}
        assert c.get(f"/v1/research/{job_id}").json()["status"] == "queued"
        assert c.get("/v1/research/nope").status_code == 404

        wf = ResearchWorkflow(ModelRouter(MockLLM(), None, MockLLM("big")), fake_ask, fake_search)
        c.portal.call(handle, job_id, jobs, lambda consumer: wf)  # run the worker's handler on the app's event loop
        job = c.get(f"/v1/research/{job_id}").json()
        assert job["status"] == "done" and len(job["result"]["subquestions"]) == 2
        assert [s["stage"] for s in job["steps"]][0] == "planned"

        assert c.post("/v1/feedback", json={"request_id": "r1", "rating": 1}).status_code == 202
        assert bus.events[-1][0] == "feedback"
        assert c.post("/v1/feedback", json={"request_id": "r1", "rating": 5}).status_code == 422
        assert "research_jobs_total" in c.get("/metrics/").text


def test_feedback_returns_503_when_broker_down():
    app = build_app(router=ModelRouter(MockLLM(), None, None), retrieval=httpx.AsyncClient(base_url="http://x"),
                    cache=AnswerCache(None), embedder=HashingEmbedder(), bus=MemoryBus(fail=True),
                    jobs=JobStore(fakeredis.FakeAsyncRedis()))
    with TestClient(app) as c:
        assert c.post("/v1/feedback", json={"request_id": "r1", "rating": -1}).status_code == 503
        assert c.post("/v1/research", json={"topic": "anything"}).status_code == 503
