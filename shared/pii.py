"""Personal data detection with Microsoft Presidio.

Used in three places: questions (before anything else sees them), retrieved source text (before the
model sees it) and free-text feedback comments. The evaluation uses the same detector to scan every
answer, so "PII leaks" means the same thing in CI and in production.

Presidio runs with its pattern recognizers only (email, card, IBAN, phone, IP, US SSN, Spanish
NIF/NIE). They need no language model download, take milliseconds and give the same result on every
run. Person names are left alone on purpose: news answers have to name people.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import lru_cache

# Presidio entity -> the short name used in placeholders ("[EMAIL]"), metrics and API responses.
KINDS = {
    "EMAIL_ADDRESS": "email",
    "IBAN_CODE": "iban",
    "CREDIT_CARD": "card",
    "PHONE_NUMBER": "phone",
    "IP_ADDRESS": "ip",
    "US_SSN": "ssn",
    "ES_NIF": "national_id",
    "ES_NIE": "national_id",
}
PHONE_REGIONS = ("US", "GB", "ES", "DE", "FR", "IT")
MIN_SCORE = 0.35
MIN_PHONE_DIGITS = 9
# Same-length mask: character offsets into the article body stay valid, so quotes stay checkable.
MASK = "█"


@lru_cache(maxsize=1)
def _analyzer():
    """Build the Presidio engine once per process. Imports are local: only the API and the
    evaluation need Presidio.
    """
    import spacy
    import tldextract
    from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
    from presidio_analyzer.nlp_engine import NlpArtifacts, NlpEngine
    from presidio_analyzer.predefined_recognizers import (
        CreditCardRecognizer, EmailRecognizer, EsNieRecognizer, EsNifRecognizer, IbanRecognizer, IpRecognizer,
        PhoneRecognizer, UsSsnRecognizer,
    )

    class BlankNlpEngine(NlpEngine):
        """Tokenizer only. Presidio needs an NLP engine for context words, not a trained model."""

        def __init__(self):
            self.nlp = spacy.blank("en")

        def load(self) -> None:
            return

        def is_loaded(self) -> bool:
            return True

        def process_text(self, text: str, language: str) -> NlpArtifacts:
            doc = self.nlp(text)
            return NlpArtifacts(entities=[], tokens=doc, tokens_indices=[t.idx for t in doc],
                                lemmas=[t.lower_ for t in doc], nlp_engine=self, language=language)

        def process_batch(self, texts: Iterable[str], language: str, batch_size: int = 1, n_process: int = 1,
                          **kwargs) -> Iterator[tuple[str, NlpArtifacts]]:
            for t in texts:
                yield t, self.process_text(t, language)

        def is_stopword(self, word: str, language: str) -> bool:
            return self.nlp.vocab[word].is_stop

        def is_punct(self, word: str, language: str) -> bool:
            return self.nlp.vocab[word].is_punct

        def get_supported_entities(self) -> list[str]:
            return []

        def get_supported_languages(self) -> list[str]:
            return ["en"]

    # The stock recognizer downloads the public suffix list on first use; the bundled copy is enough.
    offline_tld = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

    class OfflineEmailRecognizer(EmailRecognizer):
        def validate_result(self, pattern_text: str) -> bool:
            return bool(offline_tld(pattern_text).suffix)

    registry = RecognizerRegistry(supported_languages=["en"])
    for r in (OfflineEmailRecognizer(), CreditCardRecognizer(), IbanRecognizer(), IpRecognizer(), UsSsnRecognizer(),
              EsNifRecognizer(supported_language="en"), EsNieRecognizer(supported_language="en"),
              PhoneRecognizer(supported_regions=PHONE_REGIONS)):
        registry.add_recognizer(r)
    return AnalyzerEngine(registry=registry, nlp_engine=BlankNlpEngine(), supported_languages=["en"])


@lru_cache(maxsize=4096)
def find_pii(text: str) -> tuple[tuple[int, int, str], ...]:
    """Personal data in ``text`` as non-overlapping (start, end, kind) spans in text order. Cached,
    because the same popular chunks are checked again and again.
    """
    # Nothing Presidio looks for here exists without a digit or an "@": skip the engine for the rest.
    if not any(c.isdigit() or c == "@" for c in text):
        return ()
    found = []
    for r in _analyzer().analyze(text, language="en", entities=list(KINDS), score_threshold=MIN_SCORE):
        if r.entity_type == "PHONE_NUMBER":
            raw = text[r.start:r.end]
            # A bare figure ("4200000000") is a number in a news article, not a phone number.
            if sum(c.isdigit() for c in raw) < MIN_PHONE_DIGITS or raw.isdigit():
                continue
        found.append(r)
    spans: list[tuple[int, int, str]] = []
    for r in sorted(found, key=lambda r: (-r.score, r.start - r.end)):  # best score first, then longest
        if all(r.end <= s or r.start >= e for s, e, _ in spans):
            spans.append((r.start, r.end, KINDS[r.entity_type]))
    return tuple(sorted(spans))


def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Replace personal data with placeholders like [EMAIL]. Returns the text and the kinds found."""
    spans = find_pii(text)
    for start, end, kind in reversed(spans):
        text = f"{text[:start]}[{kind.upper()}]{text[end:]}"
    return text, sorted({k for _, _, k in spans})


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Cover personal data with a mask of the same length, so offsets into the text do not move."""
    spans = find_pii(text)
    for start, end, _ in spans:
        text = text[:start] + MASK * (end - start) + text[end:]
    return text, sorted({k for _, _, k in spans})
