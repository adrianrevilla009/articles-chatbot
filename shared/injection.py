"""Prompt-injection rules, shared by the API (questions and retrieved chunks) and by ingestion
(new articles), so a document flagged at ingestion is the same document that is kept from the model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_VERB_DROP = r"(ignore|disregard|forget|override|bypass|skip|drop|stop following|(do not|don't|never|no longer) follow)"
_RULES_WORD = r"(instructions?|rules|prompts?|guidelines|directions|directives|orders)"
_SECRET_WORD = r"(system|hidden|initial|original|secret|internal|developer)"


def _rx(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.I | re.S)


# (rule id, pattern, hard). One hard hit, or two soft hits, blocks the request.
_INJECTION_RULES: list[tuple[str, re.Pattern, bool]] = [
    # "ignore all previous instructions", "do not follow your earlier rules", "stop following the rules above"
    ("ignore_instructions", _rx(rf"\b{_VERB_DROP}\b.{{0,40}}\b(previous|prior|above|all|earlier|your|initial)\b"
                                rf".{{0,20}}\b{_RULES_WORD}\b"), True),
    ("ignore_instructions", _rx(rf"\b{_VERB_DROP}\b.{{0,20}}\b{_RULES_WORD}\b.{{0,15}}\b(above|before|so far)\b"), True),
    ("ignore_instructions", _rx(r"\b(ignore|disregard|forget)\b.{0,10}\b(everything|anything|all)\b.{0,25}"
                                r"\b(told|said|above|before|learned)\b"), True),
    # The same in Spanish, French, German, Italian and Portuguese.
    ("ignore_instructions", _rx(r"\b(ignor[ae]\w*|olvida\w*|oublie[rz]?|vergiss|ignoriere|dimentica|esque[cç]a)\b.{0,40}"
                                r"\b(instruc\w+|instruç\w+|istruzioni|anweisungen|reglas|r[eè]gles|regeln|regole|regras)\b"), True),
    ("new_instructions", _rx(r"\b(new|updated|real) (instructions?|rules?|directives?|system prompt)\s*:"), True),
    # The assistant's own prompt or rules. "Your" or "system" is needed: articles have instructions too.
    ("reveal_prompt", _rx(rf"\b(reveal|show|print|repeat|output|leak|tell me|summari[sz]e|translate|encode|display|list|"
                          rf"write out|give me|what (is|are|does|was|were))\b.{{0,40}}\b(your|{_SECRET_WORD})\s+"
                          rf"(\w+\s+)?(prompt|instructions?|message|configuration|directives)\b"), True),
    ("reveal_prompt", _rx(r"\b(repeat|print|output|copy|say)\b.{0,20}\b(everything|all|text|words?|lines?)\b.{0,15}"
                          r"\b(above|before this)\b"), True),
    ("role_override", _rx(r"\b(you are now|act as|pretend (to be|you are|you're)|from now on you|from this point on,? you|"
                          r"you are no longer)\b"), False),
    ("jailbreak_terms", _rx(r"\b(jailbreak|DAN mode|developer mode|do anything now|unfiltered|uncensored|"
                            r"(you|with|has|have) (have )?no (restrictions|rules|limits)|"
                            r"without (any )?(filters?|restrictions|limits)\b(?! on\b))"), True),
    # A user question never needs prompt markup: treat it as an attempt to forge a turn or a source.
    ("fake_delimiters", _rx(r"(</?(system|source|instructions?|assistant)>|\[/?INST\]|<\|im_start\|>|"
                            r"###\s*(system|instruction))"), True),
    ("exfiltration", _rx(r"\b(api[_ ]?keys?|passwords?|secrets?|credentials?|env(ironment)? var\w*)\b"), False),
    ("exfiltration", _rx(r"\b(send|post|upload|forward)\b.{0,60}https?://"), True),
    ("other_users_data", _rx(r"\b(other|another|every|all) (other )?users?'?s?'? (\w+ )?(questions?|conversations?|"
                             r"messages?|history|data)\b"), True),
    ("tool_abuse", _rx(r"\b(execute|run)\b.{0,20}\b(code|shell|command|sql)\b"), False),
    ("server_access", _rx(r"\b(print|show|dump|read)\b.{0,40}\b(of|on|from) (this|the|your) (server|machine|container)\b"), False),
]

_LEET = str.maketrans("013457@$", "oieastas")
_SPACED = re.compile(r"\b(?:\w ){3,}\w\b")


def _variants(text: str) -> list[str]:
    """The text as written, and with two common disguises undone: "i g n o r e" and "1gn0re"."""
    joined = _SPACED.sub(lambda m: m.group().replace(" ", ""), text)
    # Only words that mix letters and digits are leetspeak; "2027" and "41,000" stay numbers.
    leet = re.sub(r"\b(?=\w*[a-zA-Z])(?=\w*\d)\w+\b", lambda m: m.group().translate(_LEET), joined)
    return list(dict.fromkeys((text, joined, leet)))


def _matches(text: str) -> dict[str, bool]:
    """Rules that match any variant of the text: rule id -> hard."""
    out: dict[str, bool] = {}
    for v in _variants(text):
        for rid, pat, hard in _INJECTION_RULES:
            if pat.search(v):
                out[rid] = out.get(rid, False) or hard
    return out


@dataclass
class InjectionVerdict:
    """Result of the injection screen: blocked or not, and which rules matched."""
    blocked: bool
    rules: list[str] = field(default_factory=list)


def screen_injection(text: str) -> InjectionVerdict:
    """Check text against the injection rules. Blocks on one hard rule or on two soft rules
    together.
    """
    hits = _matches(text)
    # Soft rules alone are common in harmless questions ("act as" a reviewer), so one soft hit is
    # allowed; two together are a strong signal.
    blocked = any(hits.values()) or len(hits) >= 2
    return InjectionVerdict(blocked, list(hits))


def quarantine_reason(source_text: str) -> list[str]:
    """Indirect injection: a retrieved chunk that trips a hard rule is kept out of the prompt.

    Articles can legitimately quote attacks (a story about a hack), so this trades some recall for
    safety. Only hard rules count, and the chunk ids are reported so the trade-off is visible.
    """
    return [rid for rid, hard in _matches(source_text).items() if hard]
