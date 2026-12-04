"""Second-stage rerankers over the fused candidates.

``RERANKER`` env var:
- ``lexical`` (default): deterministic, no model. Scores query-term coverage in the
  chunk and the title, plus a small prior from the fused rank. Good enough to make the
  stage real and testable; a cross-encoder is the production choice.
- ``cross-encoder:<model>`` e.g. ``cross-encoder:cross-encoder/ms-marco-MiniLM-L-6-v2``.
  Needs ``pip install sentence-transformers`` and a model download from Hugging Face.
"""
from __future__ import annotations

import os
from typing import Any, Protocol

from shared.embedding import tokenize


class Reranker(Protocol):
    """Interface for second-stage rerankers: a ``name`` and ``rerank(query, hits)``."""
    name: str

    def rerank(self, query: str, hits: list[dict[str, Any]]) -> list[dict[str, Any]]: ...


class LexicalReranker:
    """Default reranker with no model: scores how many query words a chunk and its title contain."""
    name = "lexical-v1"

    def rerank(self, query: str, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score every hit and sort by score (chunk id breaks ties, so the order is deterministic)."""
        q = set(tokenize(query))
        n = len(hits)
        out = []
        for i, h in enumerate(hits):
            text = set(tokenize(h["text"]))
            title = set(tokenize(h["title"]))
            coverage = len(q & text) / len(q) if q else 0.0
            title_cov = len(q & title) / len(q) if q else 0.0
            prior = 1.0 - i / max(n, 1)  # keep the fused order as a tie-breaker signal
            # coverage: share of query words found in the chunk; title_cov: in the title;
            # prior: 1.0 for the first fused hit, falling towards 0 for the last. The weights add up to 1.
            score = 0.6 * coverage + 0.25 * title_cov + 0.15 * prior
            out.append({**h, "rerank_score": round(score, 6)})
        return sorted(out, key=lambda h: (-h["rerank_score"], h["chunk_id"]))


class CrossEncoderReranker:
    """Optional neural reranker: a cross-encoder reads query and chunk together and scores their
    relevance.
    """
    def __init__(self, model: str):
        from sentence_transformers import CrossEncoder  # optional dependency

        self._model = CrossEncoder(model)
        self.name = f"ce-{model}"

    def rerank(self, query: str, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Score (query, title + text) pairs with the model and sort by score."""
        if not hits:
            return []
        scores = self._model.predict([(query, f"{h['title']}\n{h['text']}") for h in hits])
        out = [{**h, "rerank_score": float(s)} for h, s in zip(hits, scores)]
        return sorted(out, key=lambda h: (-h["rerank_score"], h["chunk_id"]))


def get_reranker(spec: str | None = None) -> Reranker:
    """Build the reranker named by ``spec`` or the RERANKER env var."""
    spec = spec or os.getenv("RERANKER", "lexical")
    if spec == "lexical":
        return LexicalReranker()
    if spec.startswith("cross-encoder:"):
        return CrossEncoderReranker(spec.split(":", 1)[1])
    raise ValueError(f"unknown RERANKER {spec!r}")
