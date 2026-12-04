"""Reciprocal Rank Fusion (Cormack et al., 2009).

score(d) = sum over result lists of 1 / (k + rank(d)), rank starting at 1.
Uses ranks, not raw scores, so BM25 scores and cosine similarities need no calibration
against each other. k=60 is the value from the paper and the common default.
"""
from __future__ import annotations

from typing import Any

RRF_K = 60


def rrf(result_lists: dict[str, list[dict[str, Any]]], k: int = RRF_K, key: str = "chunk_id") -> list[dict[str, Any]]:
    """Merge several ranked lists into one. Each hit scores 1/(k + rank) in every list it appears
    in, and the scores are summed. Only ranks matter, so BM25 scores and cosine similarities
    never need to be compared. A larger ``k`` flattens the advantage of the very top ranks.
    """
    # Example with k=60: a chunk ranked 1st by BM25 and 3rd by vectors scores 1/61 + 1/63 = 0.0323;
    # a chunk ranked 1st by BM25 only scores 1/61 = 0.0164. Agreement between the stores wins.
    fused: dict[str, dict[str, Any]] = {}
    for name, results in result_lists.items():  # name is "bm25" or "vector"
        for rank, hit in enumerate(results, 1):
            # First time we see this chunk: copy its fields (minus the store-specific raw score)
            # and start its fused score at zero. Later lists only add to it.
            entry = fused.setdefault(hit[key], {**{f: v for f, v in hit.items() if f != "score"},
                                                "rrf_score": 0.0, "ranks": {}, "scores": {}})
            entry["rrf_score"] += 1.0 / (k + rank)
            entry["ranks"][name] = rank
            entry["scores"][name] = hit.get("score")
    # Ties broken by chunk id so the order is deterministic.
    return sorted(fused.values(), key=lambda h: (-h["rrf_score"], h[key]))
