"""Research worker: consumes `research.jobs`, runs the multi-agent workflow, stores the result.

    python -m api.research.worker      (same image as the API, different command)

Researchers call the API's own /v1/ask over HTTP (with contexts), so research answers go through
the same preprocess, cache, routing and postprocess as chat answers. Scale out by running more
workers: the topic has 3 partitions, so up to 3 workers share the load.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
from collections.abc import Callable

import httpx
from aiokafka import AIOKafkaConsumer

from api.access import CONSUMER_HEADER, groups_for
from api.app import router_from_env
from api.events import TOPIC_RESEARCH
from api.observability import RESEARCH_JOBS, setup_logging
from api.research.jobs import JobStore
from api.research.workflow import ResearchWorkflow

log = logging.getLogger("api.research.worker")


def http_fns(api: httpx.AsyncClient, retrieval: httpx.AsyncClient, consumer: str | None):
    """Build the two functions the workflow needs, backed by HTTP calls: ``ask`` (the API's /v1/ask,
    with contexts) and ``search`` (the retrieval service). Both act as ``consumer``, so a brief can
    only use articles its owner may read.
    """
    headers = {CONSUMER_HEADER: consumer} if consumer else {}

    async def ask(question: str, filters: dict) -> dict:
        r = await api.post("/v1/ask", json={"question": question, "include_contexts": True, "filters": filters},
                           headers=headers)
        if r.status_code != 200:
            return {"mode": f"http_{r.status_code}", "citations": []}
        return r.json()

    async def search(query: str, k: int, filters: dict) -> list[dict]:
        r = await retrieval.post("/v1/search", json={"query": query, "k": k, "filters": filters,
                                                      "access": groups_for(consumer)})
        r.raise_for_status()
        return r.json()["hits"]

    return ask, search


async def handle(job_id: str, store: JobStore,
                 make_workflow: Callable[[str | None], ResearchWorkflow]) -> None:
    """Run one job and record its progress and result. Skips jobs that expired or already finished,
    because Kafka can deliver a message twice.
    """
    job = await store.get(job_id)
    if job is None or job["status"] in ("done", "failed"):
        return  # expired, or a redelivery of a finished job
    await store.update(job_id, status="running")

    async def progress(stage: str, data: dict) -> None:
        await store.update(job_id, step={"stage": stage, **data})

    p = job["params"]
    try:
        result = await make_workflow(job.get("consumer")).run(p["topic"], p.get("max_subquestions", 4), p.get("filters"), progress)
    except Exception as e:  # noqa: BLE001
        log.exception("research job %s failed", job_id)
        await store.update(job_id, status="failed", error=repr(e))
        RESEARCH_JOBS.labels("failed").inc()
        return
    await store.update(job_id, status="done", result=result)
    RESEARCH_JOBS.labels("done").inc()


async def run() -> None:
    """Consumer loop: take one job at a time from research.jobs, run it, then commit the offset."""
    import redis.asyncio as aioredis

    store = JobStore(aioredis.from_url(os.environ["REDIS_URL"]))
    api = httpx.AsyncClient(base_url=os.getenv("API_URL", "http://api:8000"), timeout=300.0)
    retrieval = httpx.AsyncClient(base_url=os.getenv("RETRIEVAL_URL", "http://retrieval:8001"), timeout=30.0)
    router = router_from_env()  # shared by all jobs, so breaker state survives between them

    def make_workflow(consumer: str | None) -> ResearchWorkflow:
        return ResearchWorkflow(router, *http_fns(api, retrieval, consumer),
                                concurrency=int(os.getenv("RESEARCH_CONCURRENCY", "2")))

    consumer = AIOKafkaConsumer(TOPIC_RESEARCH, bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP", "redpanda:9092"),
                                group_id="research-worker", enable_auto_commit=False, auto_offset_reset="earliest")
    await consumer.start()
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    log.info("research worker consuming %s", TOPIC_RESEARCH)
    try:
        while not stop.is_set():
            batches = await consumer.getmany(timeout_ms=1000, max_records=1)
            for msgs in batches.values():
                for msg in msgs:
                    await handle(json.loads(msg.value)["job_id"], store, make_workflow)
            if batches:
                await consumer.commit()
    finally:
        await consumer.stop()
        await api.aclose()
        await retrieval.aclose()


def main() -> None:
    """Process entry point: JSON logging, then the consumer loop until SIGTERM."""
    setup_logging()
    asyncio.run(run())


if __name__ == "__main__":
    main()
