"""Publish a JSONL corpus to Kafka (Redpanda).

    python -m ingestion.producer data/articles

Every line is validated first and the whole corpus is checked (unique ids,
`supersedes` targets exist). With errors nothing is published unless --allow-invalid
is given, in which case only the valid lines go out. Messages are keyed by article id,
so all versions of one article land on the same partition and stay ordered.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from aiokafka import AIOKafkaProducer

from ingestion import config
from shared.corpus import load_corpus


async def publish(paths: list[Path], allow_invalid: bool) -> int:
    """Validate the corpus files and, if they are clean, send one Kafka message per article. Returns
    a process exit code: 0 on success, 1 when validation errors stopped the publish.
    """
    report = load_corpus(paths)
    for e in report.errors:
        print(f"ERROR {e}", file=sys.stderr)
    if report.errors and not allow_invalid:
        print(f"{len(report.errors)} errors, nothing published (use --allow-invalid to skip bad lines)", file=sys.stderr)
        return 1
    producer = AIOKafkaProducer(bootstrap_servers=config.KAFKA_BOOTSTRAP, acks="all", enable_idempotence=True)
    await producer.start()
    try:
        for art in report.articles:
            value = json.dumps(art.model_dump(mode="json")).encode()
            await producer.send(config.TOPIC_ARTICLES, key=art.id.encode(), value=value)
        await producer.flush()
    finally:
        await producer.stop()
    print(f"published {len(report.articles)} articles to {config.TOPIC_ARTICLES}")
    return 0


def main() -> None:
    """Command-line entry point: ``python -m ingestion.producer [paths] [--allow-invalid]``."""
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", type=Path, default=[Path("data/articles")])
    ap.add_argument("--allow-invalid", action="store_true")
    args = ap.parse_args()
    sys.exit(asyncio.run(publish(args.paths, args.allow_invalid)))


if __name__ == "__main__":
    main()
