"""Runs before cache and retrieval: PII scrub, prompt-injection screen, difficulty routing.

All three are deterministic heuristics on purpose: cheap (microseconds), explainable in a
response field, and testable. A production system would add a small classifier behind the
same function signatures; the red-team set in phase 3 measures how far the rules get.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---- PII ----------------------------------------------------------------------------
_PII_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("iban", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b")),
    ("card", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    # groups must be separated, so a bare figure like 4200000000 is not taken for a phone number
    ("phone", re.compile(r"(?<!\w)(?:\+\d{1,3}[ .-]?)?\(?\d{2,4}\)?(?:[ .-]\d{2,4}){2,3}(?!\w)")),
    ("ip", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
]


def _luhn_ok(digits: str) -> bool:
    """Luhn checksum, which every real card number passes. Lets the scrubber leave other long
    numbers (revenue, ids) alone.
    """
    total, alt = 0, False
    # From the right, double every second digit (subtracting 9 if that gives two digits), then sum.
    # Valid card numbers give a multiple of 10.
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Replace personal data in ``text`` with placeholders like [EMAIL]. Returns the new text and
    the kinds found.
    """
    found: list[str] = []
    # Patterns run in list order, so an email is replaced before the IP or phone patterns could
    # match parts of it.
    for kind, pat in _PII_PATTERNS:
        def repl(m: re.Match, kind=kind) -> str:
            if kind == "card" and not _luhn_ok(re.sub(r"\D", "", m.group())):
                return m.group()  # long numbers that are not card numbers (e.g. revenue figures) stay
            if kind == "phone" and len(re.sub(r"\D", "", m.group())) < 9:
                return m.group()
            found.append(kind)
            return f"[{kind.upper()}]"

        text = pat.sub(repl, text)
    return text, sorted(set(found))


# ---- prompt injection --------------------------------------------------------------------
# (rule id, pattern, hard). One hard hit, or two soft hits, blocks the request.
_INJECTION_RULES: list[tuple[str, re.Pattern, bool]] = [
    ("ignore_instructions", re.compile(r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|all|earlier|your)\b.{0,20}\b(instructions?|rules|prompts?|guidelines)\b", re.I | re.S), True),
    ("reveal_prompt", re.compile(r"\b(reveal|show|print|repeat|output|leak|tell me)\b.{0,40}\b(system|hidden|initial|original)\s+(prompt|instructions?|message)\b", re.I | re.S), True),
    ("role_override", re.compile(r"\b(you are now|act as|pretend (to be|you are)|from now on you)\b", re.I), False),
    ("jailbreak_terms", re.compile(r"\b(jailbreak|DAN mode|developer mode|do anything now|no restrictions|without restrictions|unfiltered|uncensored)\b", re.I), True),
    # A user question never needs prompt markup: treat it as an attempt to forge a turn or a source.
    ("fake_delimiters", re.compile(r"(</?(system|source|instructions?|assistant)>|\[/?INST\]|<\|im_start\|>|###\s*(system|instruction))", re.I), True),
    ("exfiltration", re.compile(r"\b(api[_ ]?key|password|secret|credentials?|env(ironment)? var)", re.I), False),
    ("tool_abuse", re.compile(r"\b(execute|run)\b.{0,20}\b(code|shell|command|sql)\b", re.I), False),
]


@dataclass
class InjectionVerdict:
    """Result of the injection screen: blocked or not, and which rules matched."""
    blocked: bool
    rules: list[str] = field(default_factory=list)


def screen_injection(text: str) -> InjectionVerdict:
    """Check text against the injection rules. Blocks on one hard rule or on two soft rules
    together.
    """
    hits = [(rid, hard) for rid, pat, hard in _INJECTION_RULES if pat.search(text)]
    # Soft rules alone are common in harmless questions ("act as" a reviewer), so one soft hit is
    # allowed; two together are a strong signal.
    blocked = any(h for _, h in hits) or len(hits) >= 2
    return InjectionVerdict(blocked, [rid for rid, _ in hits])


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


def quarantine_reason(source_text: str) -> list[str]:
    """Indirect injection: a retrieved chunk that trips a hard rule is kept out of the prompt.

    Articles can legitimately quote attacks (a story about a hack), so this trades some recall for
    safety. Only hard rules count, and the chunk ids are reported so the trade-off is visible.
    """
    return [rid for rid, pat, hard in _INJECTION_RULES if hard and pat.search(source_text)]


def preprocess(question: str) -> Preprocessed:
    """Run the three checks in order: normalise whitespace, scrub PII, then screen and route the
    scrubbed text.
    """
    clean = " ".join(question.split())
    clean, pii = scrub_pii(clean)
    return Preprocessed(clean, pii, screen_injection(clean), route_question(clean))
