"""Text embedders shared by ingestion (documents) and retrieval (queries).

Both sides MUST use the same embedder, so it is chosen by one env var, ``EMBEDDER``:

- ``hashing`` (default): deterministic feature-hashing of word unigrams and bigrams.
  No model download, no GPU, identical output on every machine, which keeps CI and the
  synthetic golden set deterministic. It captures lexical overlap, not meaning, so it is a
  stand-in for a real model, not a recommendation.
- ``ollama:<model>`` e.g. ``ollama:nomic-embed-text``: embeddings from a local Ollama
  (``OLLAMA_URL``, default http://host.docker.internal:11434). Real semantic search, no Python ML deps.
- ``sentence-transformers:<model>`` e.g. ``sentence-transformers:all-MiniLM-L6-v2``.
  Needs ``pip install sentence-transformers`` and a model download from Hugging Face,
  which has to happen on a machine with open network access.

``embed(texts, kind)`` takes ``kind="document"`` (ingestion) or ``kind="query"`` (retrieval):
some models, nomic-embed-text included, are trained with a different prefix for each.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from functools import lru_cache
from typing import Protocol

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with "
    "what which who how why when did does do".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hashing-v1-{dim}"

    def _vec(self, text: str) -> list[float]:
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        counts: dict[str, int] = {}
        for f in feats:
            counts[f] = counts.get(f, 0) + 1
        v = [0.0] * self.dim
        for f, c in counts.items():
            h = hashlib.blake2b(f.encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if h[4] & 1 else -1.0
            v[idx] += sign * (1.0 + math.log(c))
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]:
        return [self._vec(t) for t in texts]


class SentenceTransformerEmbedder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self._model = SentenceTransformer(model)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.name = f"st-{model}"

    def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True).tolist()


class OllamaEmbedder:
    """Calls Ollama's /api/embed. The dimension is discovered with one call at start-up."""

    PREFIXES = {"nomic-embed-text": {"document": "search_document: ", "query": "search_query: "}}

    def __init__(self, model: str, base_url: str | None = None, timeout_s: float = 60.0):
        import httpx

        self.model = model
        self.name = f"ollama-{model}"
        self._http = httpx.Client(base_url=base_url or os.getenv("OLLAMA_URL", "http://host.docker.internal:11434"),
                                  timeout=httpx.Timeout(timeout_s, connect=3.0))
        self._prefix = self.PREFIXES.get(model.split(":")[0], {})
        self.dim = len(self.embed(["dimension probe"])[0])

    def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]:
        pre = self._prefix.get(kind, "")
        r = self._http.post("/api/embed", json={"model": self.model, "input": [pre + t for t in texts]})
        r.raise_for_status()
        out = []
        for v in r.json()["embeddings"]:
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


@lru_cache(maxsize=4)
def get_embedder(spec: str | None = None) -> Embedder:
    spec = spec or os.getenv("EMBEDDER", "hashing")
    if spec == "hashing":
        return HashingEmbedder()
    if spec.startswith("ollama:"):
        return OllamaEmbedder(spec.split(":", 1)[1])
    if spec.startswith("sentence-transformers:"):
        return SentenceTransformerEmbedder(spec.split(":", 1)[1])
    raise ValueError(f"unknown EMBEDDER {spec!r}")
