"""Which articles a caller may see.

Kong authenticates the API key and sets X-Consumer-Username, overwriting anything the client sent.
The API maps that consumer to reader groups; retrieval then filters both stores by the article's
``access`` field. An unknown or missing consumer gets ``public`` only, so every mistake fails closed.

The header is trusted, so the API port must not be reachable except through the gateway (Compose
binds it to localhost for debugging).
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from functools import lru_cache

CONSUMER_HEADER = "x-consumer-username"
DEFAULT_GROUPS = '{"analyst": ["public", "subscribers"]}'


@lru_cache(maxsize=1)
def _groups() -> dict[str, list[str]]:
    """Consumer to groups map from the ACCESS_GROUPS env var (JSON)."""
    return json.loads(os.getenv("ACCESS_GROUPS") or DEFAULT_GROUPS)


def consumer_of(headers: Mapping[str, str]) -> str | None:
    """The authenticated consumer name, or None for direct calls."""
    return headers.get(CONSUMER_HEADER)


def groups_for(consumer: str | None) -> list[str]:
    """Reader groups of a consumer, sorted so they can be part of a cache key."""
    return sorted(set(_groups().get(consumer or "", [])) | {"public"})
