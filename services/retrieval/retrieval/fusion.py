"""Reciprocal Rank Fusion (Cormack et al., 2009).

score(d) = sum over result lists of 1 / (k + rank(d)), rank starting at 1.
Uses ranks, not raw scores, so BM25 scores and cosine similarities need no calibration
against each other. k=60 is the value from the paper and the common default.
"""
from __future__ import annotations

from typing import Any

RRF_K = 60


def rrf(result_lists: dict[str, list[dict[str, Any]]], k: int = RRF_K, key: str = "chunk_id") -> list[dict[str, Any]]:
    fused: dict[str, dict[str, Any]] = {}
    for name, results in result_lists.items():
        for rank, hit in enumerate(results, 1):
            entry = fused.setdefault(hit[key], {**{f: v for f, v in hit.items() if f != "score"},
                                                "rrf_score": 0.0, "ranks": {}, "scores": {}})
            entry["rrf_score"] += 1.0 / (k + rank)
            entry["ranks"][name] = rank
            entry["scores"][name] = hit.get("score")
    # Ties broken by chunk id so the order is deterministic.
    return sorted(fused.values(), key=lambda h: (-h["rrf_score"], h[key]))
