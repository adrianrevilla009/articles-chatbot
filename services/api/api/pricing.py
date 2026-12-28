"""What a model call costs, from its token usage.

Prices are USD per million tokens (input, output). Override or extend them with MODEL_PRICES_USD, a
JSON object like {"claude-opus-5-5": [4, 20]}. USD_TO_EUR defaults to 1.0, which overstates the cost
in euros while a dollar is worth less than a euro; set it to the current rate for exact figures.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

# Anthropic list prices, checked 2026-12: https://platform.claude.com/docs/en/about-claude/pricing
_PRICES = {
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-haiku-5-5": (0.1, 0.5),
}
_FREE_PROVIDERS = ("mock-", "ollama:")  # run on our own hardware


@lru_cache(maxsize=1)
def _table() -> dict[str, tuple[float, float]]:
    return {**_PRICES, **{k: tuple(v) for k, v in json.loads(os.getenv("MODEL_PRICES_USD") or "{}").items()}}


def cost_eur(model: str, usage: dict[str, int]) -> float | None:
    """Cost of one call in euros. None when the price is unknown: an unpriced model must show up as
    a gap in the metrics, never as a free one.
    """
    if model.startswith(_FREE_PROVIDERS):
        return 0.0
    price = _table().get(model.split(":", 1)[-1])
    if price is None or not usage:
        return None
    usd = (usage.get("prompt_tokens", 0) * price[0] + usage.get("completion_tokens", 0) * price[1]) / 1e6
    return round(usd * float(os.getenv("USD_TO_EUR", "1.0")), 6)
