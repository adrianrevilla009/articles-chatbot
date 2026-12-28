"""Runs before cache and retrieval: PII scrub, prompt-injection screen, difficulty routing.

All three are deterministic on purpose: cheap, explainable in a response field, and testable. PII
detection is Presidio (shared/pii.py), the injection rules are in shared/injection.py. A production
system would add a small classifier behind the same signatures; the red-team set measures how far
the rules get.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from shared.injection import InjectionVerdict, quarantine_reason, screen_injection
from shared.pii import scrub_pii

__all__ = ["preprocess", "quarantine_reason", "route_question", "screen_injection", "scrub_pii"]

# ---- difficulty routing ------------------------------------------------------------------
_HARD_CUES = re.compile(
    r"\b(why|compare|comparison|versus|vs\.?|difference|differences|explain|analy[sz]e|implications?|impact|"
    r"trade-?offs?|summari[sz]e|pros and cons|what would happen|predict|should)\b", re.I)
_MULTI_PART = re.compile(r"\?.+\?|\b(and also|as well as|both|each of)\b", re.I | re.S)


@dataclass
class Route:
    """Which model size should answer ("small" or "big") and why."""
    model: str  # "small" | "big"
    reasons: list[str]


def route_question(question: str) -> Route:
    """Small model for lookups ("what was X's revenue"), big model for reasoning and synthesis."""
    reasons = []
    if len(question.split()) > 25:
        reasons.append("long_question")
    if _HARD_CUES.search(question):
        reasons.append("reasoning_cue")
    if _MULTI_PART.search(question):
        reasons.append("multi_part")
    return Route("big" if reasons else "small", reasons or ["simple_lookup"])


@dataclass
class Preprocessed:
    """Output of preprocess(): the cleaned question and what each check found."""
    question: str  # scrubbed: this is what goes to cache, retrieval, models and logs
    pii: list[str]
    injection: InjectionVerdict
    route: Route


def preprocess(question: str) -> Preprocessed:
    """Run the three checks in order: normalise whitespace, scrub PII, then screen and route the
    scrubbed text.
    """
    clean = " ".join(question.split())
    clean, pii = scrub_pii(clean)
    return Preprocessed(clean, pii, screen_injection(clean), route_question(clean))
