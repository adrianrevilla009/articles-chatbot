"""Kafka event bus for the API: trace events, feedback, research jobs.

Topics (created by the `topics` service in Compose):
    traces          one event per /v1/ask request (stages, models, outcome). For offline analysis
                    and for mining new golden-set items from real traffic.
    feedback        user ratings from POST /v1/feedback, keyed by request id
    escalations     questions a user passed to a person, for the support queue
    eval.samples    a sample of answers with their contexts, for the online LLM judge (off by default)
    research.jobs   async research requests, consumed by the research worker

Publishing traces is fire-and-forget: a broker outage must never fail a user request.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

log = logging.getLogger("api.events")

TOPIC_TRACES = os.getenv("TOPIC_TRACES", "traces")
TOPIC_FEEDBACK = os.getenv("TOPIC_FEEDBACK", "feedback")
TOPIC_ESCALATIONS = os.getenv("TOPIC_ESCALATIONS", "escalations")
TOPIC_SAMPLES = os.getenv("TOPIC_SAMPLES", "eval.samples")
TOPIC_RESEARCH = os.getenv("TOPIC_RESEARCH", "research.jobs")


class KafkaBus:
    """Publishes JSON events to Kafka. The producer is created on first use, so the API starts even
    when Kafka is not up yet.
    """
    def __init__(self, bootstrap: str):
        self.bootstrap = bootstrap
        self._producer = None
        self.dropped = 0

    async def _get(self):
        """Return the producer, starting it on first call."""
        if self._producer is None:
            from aiokafka import AIOKafkaProducer

            p = AIOKafkaProducer(bootstrap_servers=self.bootstrap, acks="all", request_timeout_ms=5000)
            await p.start()
            self._producer = p
        return self._producer

    async def publish(self, topic: str, key: str, value: dict[str, Any]) -> None:
        """Raises on failure: callers that must not fail use publish_nowait."""
        p = await self._get()
        await p.send_and_wait(topic, key=key.encode(), value=json.dumps(value, default=str).encode())

    async def publish_nowait(self, topic: str, key: str, value: dict[str, Any]) -> None:
        """Publish, but on failure only count and log it. Used for trace events, which must never
        fail a user request.
        """
        try:
            await self.publish(topic, key, value)
        except Exception as e:  # noqa: BLE001
            self.dropped += 1
            log.warning("dropped %s event: %r", topic, e)

    async def close(self) -> None:
        """Flush and stop the producer on shutdown."""
        if self._producer is not None:
            await self._producer.stop()


class MemoryBus:
    """For tests and for running the API without Kafka."""

    def __init__(self, fail: bool = False):
        self.events: list[tuple[str, str, dict]] = []
        self.fail = fail
        self.dropped = 0

    async def publish(self, topic: str, key: str, value: dict[str, Any]) -> None:
        if self.fail:
            raise ConnectionError("broker down")
        self.events.append((topic, key, value))

    async def publish_nowait(self, topic: str, key: str, value: dict[str, Any]) -> None:
        try:
            await self.publish(topic, key, value)
        except Exception:  # noqa: BLE001
            self.dropped += 1

    async def close(self) -> None:
        return None
