"""Turn one raw Kafka message into indexed chunks. Kept free of Kafka so it is unit-testable."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from shared.article_schema import Article, Chunk
from shared.chunking import chunk_article
from shared.embedding import Embedder
from shared.injection import quarantine_reason


class InvalidArticle(Exception):
    pass


@dataclass
class Prepared:
    """An article that passed validation, with its chunks already embedded and ready to index."""
    article: Article
    chunks: list[Chunk]
    suspicious: dict[str, list[str]] = field(default_factory=dict)  # chunk id -> injection rules it matched


def prepare(raw: bytes, embedder: Embedder, max_chars: int, overlap: int) -> Prepared:
    """Validate, chunk and embed. Raises InvalidArticle for anything that belongs in the DLQ."""
    try:
        article = Article.model_validate(json.loads(raw))
    except (json.JSONDecodeError, UnicodeDecodeError, ValidationError) as e:
        raise InvalidArticle(str(e)) from e
    chunks = chunk_article(article, max_chars, overlap)
    if not chunks:
        raise InvalidArticle(f"{article.id}: body produced no chunks")
    # Embed title + chunk text: the title carries context a mid-article chunk lacks.
    vectors = embedder.embed([f"{article.title}\n{c.text}" for c in chunks], "document")
    for c, v in zip(chunks, vectors):
        c.embedding = v
    # Suspicious chunks are indexed but never reach a model: the API drops them at query time with the
    # same rules. Here they are reported, so a person can look at the document.
    suspicious = {c.chunk_id: r for c in chunks if (r := quarantine_reason(c.text))}
    return Prepared(article, chunks, suspicious)


class Indexer:
    """Writes one article to both stores. Replaces any earlier version of the article,
    so re-ingesting is idempotent even when the new body yields fewer chunks."""

    def __init__(self, opensearch, qdrant):
        self.os = opensearch
        self.qd = qdrant

    async def index(self, p: Prepared) -> None:
        await self.os.delete_article(p.article.id)
        await self.qd.delete_article(p.article.id)
        await self.os.upsert(p.chunks)
        await self.qd.upsert(p.chunks)
