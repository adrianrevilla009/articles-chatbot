"""Kafka consumer: articles.raw -> validate -> chunk -> embed -> OpenSearch + Qdrant.

Delivery is at-least-once: offsets are committed only after a batch is indexed, and
indexing is idempotent (stable chunk ids, delete-then-upsert per article). Invalid
messages go to the dead-letter topic with the error, and never block the partition.
"""
from __future__ import annotations

import asyncio
import json
import logging
import signal

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer

from ingestion import config
from ingestion.pipeline import Indexer, InvalidArticle, prepare
from shared.embedding import get_embedder
from shared.stores import OpenSearchStore, QdrantStore

log = logging.getLogger("ingestion.worker")


async def wait_for_stores(os_store: OpenSearchStore, qd_store: QdrantStore, attempts: int = 60) -> None:
    for _ in range(attempts):
        if await os_store.ping() and await qd_store.ping():
            return
        log.info("waiting for OpenSearch and Qdrant ...")
        await asyncio.sleep(2)
    raise RuntimeError("stores not reachable")


async def run() -> None:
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
            batches = await consumer.getmany(timeout_ms=1000, max_records=100)
            for msgs in batches.values():
                for msg in msgs:
                    try:
                        prepared = prepare(msg.value, embedder, config.CHUNK_MAX_CHARS, config.CHUNK_OVERLAP)
                    except InvalidArticle as e:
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
                    log.info(json.dumps({"event": "indexed", "article_id": prepared.article.id,
                                         "chunks": len(prepared.chunks)}))
            if batches:
                await consumer.commit()
    finally:
        await consumer.stop()
        await dlq.stop()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(run())


if __name__ == "__main__":
    main()
