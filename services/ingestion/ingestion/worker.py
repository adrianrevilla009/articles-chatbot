"""Kafka consumer: articles.raw -> validate -> chunk -> embed -> OpenSearch + Qdrant.

Delivery is at-least-once: offsets are committed only after a batch is indexed, and
indexing is idempotent (stable chunk ids, delete-then-upsert per article). Invalid
messages go to the dead-letter topic with the error, and never block the partition.
Articles with suspicious text are reported on articles.quarantine for a person to review.
"""
from __future__ import annotations

import asyncio
import json
import logging
import signal
import time

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer

from prometheus_client import start_http_server

from ingestion import config
from ingestion.metrics import MESSAGES, SEARCHABLE_SECONDS, SUSPICIOUS
from ingestion.pipeline import Indexer, InvalidArticle, prepare
from shared.embedding import get_embedder
from shared.stores import OpenSearchStore, QdrantStore

log = logging.getLogger("ingestion.worker")


async def wait_for_stores(os_store: OpenSearchStore, qd_store: QdrantStore, attempts: int = 60) -> None:
    """Poll OpenSearch and Qdrant until both answer. Containers start in any order, so the worker
    waits instead of crashing.
    """
    for _ in range(attempts):
        if await os_store.ping() and await qd_store.ping():
            return
        log.info("waiting for OpenSearch and Qdrant ...")
        await asyncio.sleep(2)
    raise RuntimeError("stores not reachable")


async def bump_corpus_version(redis) -> None:
    """Every cached answer is keyed by this version, so new or corrected articles invalidate the cache."""
    if redis is None:
        return
    try:
        await redis.incr("corpus:version")
    except Exception as e:  # noqa: BLE001 - the cache is an optimisation, never block ingestion on it
        log.warning("could not bump corpus version: %r", e)


async def run() -> None:
    """Main loop: prepare the stores, then consume articles.raw in batches, index each article, and
    commit the batch.
    """
    embedder = get_embedder()
    os_store = OpenSearchStore(config.OPENSEARCH_URL, config.INDEX_NAME)
    qd_store = QdrantStore(config.QDRANT_URL, config.INDEX_NAME)
    await wait_for_stores(os_store, qd_store)
    await os_store.ensure_index()
    await qd_store.ensure_collection(embedder.dim, embedder.name)
    indexer = Indexer(os_store, qd_store)

    consumer = AIOKafkaConsumer(
        config.TOPIC_ARTICLES,
        bootstrap_servers=config.KAFKA_BOOTSTRAP,
        group_id=config.CONSUMER_GROUP,
        enable_auto_commit=False,
        auto_offset_reset="earliest",
    )
    redis = None
    if config.REDIS_URL:
        import redis.asyncio as aioredis

        redis = aioredis.from_url(config.REDIS_URL, socket_timeout=1.0)
    dlq = AIOKafkaProducer(bootstrap_servers=config.KAFKA_BOOTSTRAP, acks="all")
    await consumer.start()
    await dlq.start()
    log.info("consuming %s with embedder %s", config.TOPIC_ARTICLES, embedder.name)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    try:
        while not stop.is_set():
            # Up to 100 messages from all assigned partitions; waits at most 1 s when the topic is idle.
            batches = await consumer.getmany(timeout_ms=1000, max_records=100)
            for msgs in batches.values():
                for msg in msgs:
                    try:
                        prepared = prepare(msg.value, embedder, config.CHUNK_MAX_CHARS, config.CHUNK_OVERLAP)
                    except InvalidArticle as e:
                        MESSAGES.labels("invalid").inc()
                        log.warning("invalid article at offset %s -> DLQ: %s", msg.offset, e)
                        await dlq.send_and_wait(
                            config.TOPIC_DLQ,
                            key=msg.key,
                            value=msg.value,
                            headers=[("error", str(e)[:1000].encode()), ("source_offset", str(msg.offset).encode())],
                        )
                        continue
                    # Store errors propagate: the batch is not committed and is redelivered on restart.
                    await indexer.index(prepared)
                    MESSAGES.labels("indexed").inc()
                    # Both stores answer only once the write is visible to searches, so "now" is the
                    # moment it became searchable. msg.timestamp is when the producer published it.
                    SEARCHABLE_SECONDS.observe(max(0.0, time.time() - msg.timestamp / 1000))
                    if prepared.suspicious:
                        SUSPICIOUS.inc()
                        log.warning("suspicious text in %s: %s", prepared.article.id, prepared.suspicious)
                        await dlq.send_and_wait(config.TOPIC_QUARANTINE, key=msg.key, value=json.dumps(
                            {"article_id": prepared.article.id, "chunks": prepared.suspicious}).encode())
                    log.info(json.dumps({"event": "indexed", "article_id": prepared.article.id,
                                         "chunks": len(prepared.chunks)}))
            if batches:
                # Commit only now, after every message in the batch was indexed or sent to the DLQ.
                # A crash before this line means the batch is read again, which is safe because
                # indexing replaces an article instead of adding to it.
                await consumer.commit()
                await bump_corpus_version(redis)
    finally:
        await consumer.stop()
        await dlq.stop()


def main() -> None:
    """Process entry point: set up logging and run the consumer loop until SIGTERM."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    start_http_server(config.METRICS_PORT)
    asyncio.run(run())


if __name__ == "__main__":
    main()
