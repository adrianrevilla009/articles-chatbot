"""Thin async REST clients for the two search stores, over plain HTTP/JSON.

Shared by the ingestion worker (writes) and the retrieval service (reads), so the
index mapping and the payload shape are defined once.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

import httpx

from shared.article_schema import Chunk

# Metadata fields every hit carries back to the caller.
HIT_FIELDS = [
    "chunk_id", "article_id", "text", "char_start", "char_end", "title", "url", "source",
    "published_at", "updated_at", "license", "language", "authors", "section", "tags", "supersedes",
    "access",
]

OPENSEARCH_MAPPING: dict[str, Any] = {
    "settings": {"index": {"number_of_shards": 1, "number_of_replicas": 0}},
    "mappings": {
        "dynamic": "strict",
        "properties": {
            "chunk_id": {"type": "keyword"},
            "article_id": {"type": "keyword"},
            # Phase 1 uses the english analyzer for every document; the `language`
            # field is stored so per-language analyzers can be added later.
            "text": {"type": "text", "analyzer": "english"},
            "title": {"type": "text", "analyzer": "english"},
            "char_start": {"type": "integer"},
            "char_end": {"type": "integer"},
            "url": {"type": "keyword", "index": False},
            "source": {"type": "keyword"},
            "published_at": {"type": "date"},
            "updated_at": {"type": "date"},
            "license": {"type": "keyword"},
            "language": {"type": "keyword"},
            "authors": {"type": "keyword"},
            "section": {"type": "keyword"},
            "tags": {"type": "keyword"},
            "supersedes": {"type": "keyword"},
            "access": {"type": "keyword"},
        },
    },
}


def point_id(chunk_id: str) -> str:
    """Qdrant ids must be ints or UUIDs; derive a stable UUID from the chunk id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"articles-chatbot/{chunk_id}"))


def _chunk_doc(chunk: Chunk) -> dict[str, Any]:
    """The JSON stored for a chunk: every field except the embedding (vectors live only in Qdrant)."""
    return chunk.model_dump(mode="json", exclude={"embedding"})


class OpenSearchStore:
    """Keyword (BM25) side of the hybrid search, talking to OpenSearch over its REST API."""
    def __init__(self, url: str, index: str = "chunks", client: httpx.AsyncClient | None = None):
        self.index = index
        self.http = client or httpx.AsyncClient(base_url=url, timeout=10.0)

    async def ensure_index(self) -> None:
        """Create the index with OPENSEARCH_MAPPING, or add fields introduced since it was created.
        Safe to call on every start.
        """
        r = await self.http.head(f"/{self.index}")
        if r.status_code == 404:
            r = await self.http.put(f"/{self.index}", json=OPENSEARCH_MAPPING)
            if r.status_code >= 400 and "resource_already_exists" not in r.text:
                r.raise_for_status()
            return
        r = await self.http.put(f"/{self.index}/_mapping", json=OPENSEARCH_MAPPING["mappings"])
        r.raise_for_status()

    async def delete_article(self, article_id: str) -> None:
        """Delete every chunk of one article. Called before re-indexing it so no old chunks are left
        behind.
        """
        r = await self.http.post(
            f"/{self.index}/_delete_by_query?refresh=true&conflicts=proceed",
            json={"query": {"term": {"article_id": article_id}}},
        )
        r.raise_for_status()

    async def upsert(self, chunks: list[Chunk]) -> None:
        """Index chunks with one bulk request, using the chunk id as document id so a re-index
        overwrites instead of duplicating.
        """
        if not chunks:
            return
        lines: list[str] = []
        for c in chunks:
            lines.append(json.dumps({"index": {"_index": self.index, "_id": c.chunk_id}}))
            lines.append(json.dumps(_chunk_doc(c)))
        r = await self.http.post(
            "/_bulk?refresh=wait_for",
            content="\n".join(lines) + "\n",
            headers={"Content-Type": "application/x-ndjson"},
        )
        r.raise_for_status()
        body = r.json()
        if body.get("errors"):
            first = next(i for i in body["items"] if i["index"].get("error"))
            raise RuntimeError(f"OpenSearch bulk error: {first['index']['error']}")

    async def search(self, query: str, size: int, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """BM25 search over chunk text and title (title counts double), restricted by the filters.
        Returns hits in rank order.
        """
        body = {
            "size": size,
            "_source": HIT_FIELDS,
            "query": {
                "bool": {
                    "must": {"multi_match": {"query": query, "fields": ["title^2", "text"]}},
                    "filter": _os_filters(filters),
                }
            },
        }
        r = await self.http.post(f"/{self.index}/_search", json=body)
        r.raise_for_status()
        return [{**h["_source"], "score": h["_score"]} for h in r.json()["hits"]["hits"]]

    async def superseded_by(self, article_ids: list[str], access: list[str]) -> dict[str, list[str]]:
        """For each given article id, which articles declare they supersede it. Only articles the
        reader's ``access`` groups may see: even the id of a restricted article is a leak.
        """
        if not article_ids:
            return {}
        # The link is stored on the newer article ("I supersede X"), but we need the reverse
        # ("X is superseded by ..."). One aggregation does it: find chunks whose `supersedes`
        # contains any of our ids, group them by that id ("old"), and inside each group list the
        # article ids that point at it ("new"). size 0 because we only want the groups, not the hits.
        body = {
            "size": 0,
            "query": {"bool": {"filter": [{"terms": {"supersedes": article_ids}}, {"terms": {"access": access}}]}},
            "aggs": {
                "old": {
                    "terms": {"field": "supersedes", "size": 1000, "include": article_ids},
                    "aggs": {"new": {"terms": {"field": "article_id", "size": 100}}},
                }
            },
        }
        r = await self.http.post(f"/{self.index}/_search", json=body)
        r.raise_for_status()
        out: dict[str, list[str]] = {}
        for b in r.json()["aggregations"]["old"]["buckets"]:
            out[b["key"]] = sorted(x["key"] for x in b["new"]["buckets"])
        return out

    async def ping(self) -> bool:
        """True if OpenSearch answers. Used by health checks and the worker's start-up wait."""
        try:
            return (await self.http.get("/_cluster/health")).status_code == 200
        except httpx.HTTPError:
            return False


def _os_filters(filters: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Translate the API's filters into OpenSearch ``filter`` clauses (exact term matches and a date
    range).
    """
    out: list[dict[str, Any]] = []
    for key, val in (filters or {}).items():
        if val in (None, [], ""):
            continue
        if key == "published_after":
            out.append({"range": {"published_at": {"gte": val}}})
        elif isinstance(val, list):
            out.append({"terms": {key: val}})
        else:
            out.append({"term": {key: val}})
    return out


def _qdrant_filter(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Translate the same filters into Qdrant's filter syntax, so both stores search the same subset
    of chunks.
    """
    must: list[dict[str, Any]] = []
    for key, val in (filters or {}).items():
        if val in (None, [], ""):
            continue
        if key == "published_after":
            must.append({"key": "published_at", "range": {"gte": val}})
        elif isinstance(val, list):
            must.append({"key": key, "match": {"any": val}})
        else:
            must.append({"key": key, "match": {"value": val}})
    return {"must": must} if must else None


class QdrantStore:
    """Vector side of the hybrid search, talking to Qdrant over its REST API."""
    def __init__(self, url: str, collection: str = "chunks", client: httpx.AsyncClient | None = None):
        self.collection = collection
        self.http = client or httpx.AsyncClient(base_url=url, timeout=10.0)

    async def ensure_collection(self, dim: int, embedder_name: str) -> None:
        """Create the collection for vectors of size ``dim`` with cosine distance, plus indexes on
        the filter fields. If the collection exists with another vector size, stop with a clear
        error: the embedder changed and the index must be rebuilt.
        """
        r = await self.http.get(f"/collections/{self.collection}")
        if r.status_code == 200:
            size = r.json()["result"]["config"]["params"]["vectors"]["size"]
            if size != dim:
                raise RuntimeError(
                    f"Qdrant collection {self.collection!r} has dim {size}, embedder {embedder_name} has {dim}. "
                    "Drop the collection (make reset) after changing EMBEDDER."
                )
            return
        r = await self.http.put(
            f"/collections/{self.collection}",
            json={"vectors": {"size": dim, "distance": "Cosine"}},
        )
        if r.status_code >= 400 and "already exists" not in r.text:
            r.raise_for_status()
        for field, schema in [("article_id", "keyword"), ("section", "keyword"), ("tags", "keyword"),
                              ("source", "keyword"), ("access", "keyword"), ("published_at", "datetime")]:
            await self.http.put(
                f"/collections/{self.collection}/index?wait=true",
                json={"field_name": field, "field_schema": schema},
            )

    async def delete_article(self, article_id: str) -> None:
        """Delete every point (chunk vector) of one article."""
        r = await self.http.post(
            f"/collections/{self.collection}/points/delete?wait=true",
            json={"filter": {"must": [{"key": "article_id", "match": {"value": article_id}}]}},
        )
        r.raise_for_status()

    async def upsert(self, chunks: list[Chunk]) -> None:
        """Write chunk vectors with their metadata as payload. Point ids come from point_id(), so
        re-indexing overwrites.
        """
        if not chunks:
            return
        points = []
        for c in chunks:
            if c.embedding is None:
                raise ValueError(f"chunk {c.chunk_id} has no embedding")
            points.append({"id": point_id(c.chunk_id), "vector": c.embedding, "payload": _chunk_doc(c)})
        r = await self.http.put(f"/collections/{self.collection}/points?wait=true", json={"points": points})
        r.raise_for_status()

    async def search(self, vector: list[float], size: int, filters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Nearest-neighbour search for ``vector`` within the filters. Returns hits in rank order."""
        body: dict[str, Any] = {"query": vector, "limit": size, "with_payload": HIT_FIELDS}
        flt = _qdrant_filter(filters)
        if flt:
            body["filter"] = flt
        r = await self.http.post(f"/collections/{self.collection}/points/query", json=body)
        r.raise_for_status()
        return [{**p["payload"], "score": p["score"]} for p in r.json()["result"]["points"]]

    async def ping(self) -> bool:
        """True if Qdrant answers."""
        try:
            return (await self.http.get("/readyz")).status_code == 200
        except httpx.HTTPError:
            return False
