"""In-memory stand-ins for OpenSearch and Qdrant with the same async interface as shared.stores."""
from __future__ import annotations

from shared.embedding import tokenize


def _matches(doc: dict, filters: dict | None) -> bool:
    for k, v in (filters or {}).items():
        if k == "published_after":
            if doc["published_at"] < v:
                return False
        elif isinstance(v, list):
            if not set(v) & set(doc.get(k) or []):
                return False
        elif doc.get(k) != v:
            return False
    return True


class _Base:
    def __init__(self):
        self.docs: dict[str, dict] = {}
        self.calls: list[str] = []

    async def delete_article(self, article_id):
        self.calls.append(f"delete:{article_id}")
        self.docs = {k: d for k, d in self.docs.items() if d["article_id"] != article_id}

    async def upsert(self, chunks):
        self.calls.append(f"upsert:{len(chunks)}")
        for c in chunks:
            self.docs[c.chunk_id] = {**c.model_dump(mode="json", exclude={"embedding"}), "_vec": c.embedding}

    async def ping(self):
        return True


class FakeOpenSearch(_Base):
    async def search(self, query, size, filters=None):
        q = set(tokenize(query))
        scored = []
        for d in self.docs.values():
            if not _matches(d, filters):
                continue
            s = len(q & set(tokenize(d["text"]))) + 2 * len(q & set(tokenize(d["title"])))
            if s:
                scored.append({**{k: v for k, v in d.items() if k != "_vec"}, "score": float(s)})
        return sorted(scored, key=lambda x: (-x["score"], x["chunk_id"]))[:size]

    async def superseded_by(self, article_ids, access):
        out: dict[str, set] = {}
        for d in self.docs.values():
            if not set(access) & set(d["access"]):
                continue
            for old in d.get("supersedes", []):
                if old in article_ids:
                    out.setdefault(old, set()).add(d["article_id"])
        return {k: sorted(v) for k, v in out.items()}


class FakeQdrant(_Base):
    async def search(self, vector, size, filters=None):
        scored = [
            {**{k: v for k, v in d.items() if k != "_vec"}, "score": sum(a * b for a, b in zip(vector, d["_vec"]))}
            for d in self.docs.values()
            if _matches(d, filters)
        ]
        return sorted(scored, key=lambda x: (-x["score"], x["chunk_id"]))[:size]
