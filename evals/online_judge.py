"""Judge a sample of production answers: faithfulness and answer relevancy.

    JUDGE_SAMPLE_RATE=0.05 docker compose --profile judge up -d

The API copies a share of its answers (question scrubbed of personal data, answer, contexts) to the
Kafka topic ``eval.samples``. This worker scores them with the judges of evals/judge_eval.py and
exposes the scores to Prometheus on METRICS_PORT (default 9101), where alerts watch them. With
Langfuse configured, each score is also attached to the trace of the request.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os

from evals.judge_eval import ONLINE_METRICS, Judge

log = logging.getLogger("evals.online_judge")


async def handle(sample: dict, judge, scores, errors, tracing) -> None:
    """Judge one sample and publish the scores."""
    row = {**sample, "id": sample["request_id"]}
    for name, value in (await judge.score(row, ONLINE_METRICS)).items():
        if value is None:
            errors.labels(name).inc()
            continue
        scores.labels(name).observe(value)
        tracing.score(sample["request_id"], name, value)


async def run() -> None:
    """Consume samples one at a time: the judge is the bottleneck, and Kafka keeps the queue."""
    from aiokafka import AIOKafkaConsumer
    from prometheus_client import Counter, Histogram, start_http_server

    from api.tracing import Tracing

    scores = Histogram("online_judge_score", "LLM judge scores of sampled answers", ["metric"],
                       buckets=(0, 0.25, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0))
    errors = Counter("online_judge_errors_total", "Samples the judge could not score", ["metric"])
    for name in ONLINE_METRICS:  # start at zero, so the first score is already an increase
        scores.labels(name), errors.labels(name)
    start_http_server(int(os.getenv("METRICS_PORT", "9101")))
    judge = Judge(os.getenv("JUDGE", "ollama:qwen2.5:7b"), os.getenv("JUDGE_EMBEDDINGS", "ollama:nomic-embed-text"))
    tracing = Tracing.from_env()
    consumer = AIOKafkaConsumer(os.getenv("TOPIC_SAMPLES", "eval.samples"),
                                bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP", "redpanda:9092"),
                                group_id="online-judge", auto_offset_reset="earliest",
                                max_poll_interval_ms=1_800_000)  # a local judge can take minutes per answer
    await consumer.start()
    log.info("judging samples with %s", judge.spec)
    try:
        async for msg in consumer:
            await handle(json.loads(msg.value), judge, scores, errors, tracing)
    finally:
        await consumer.stop()
        await tracing.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    asyncio.run(run())
