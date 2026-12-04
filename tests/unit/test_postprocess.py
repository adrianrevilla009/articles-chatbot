from api.llm.base import Generation, Quote, Source
from api.postprocess import check_answer

TEXT = ("Acme Corp restated its third-quarter revenue to 3.9 billion dollars on Monday. "
        "The company said a contract had been booked in the wrong quarter.")
SRC = [Source(1, "acme", "acme#0", "Acme restates revenue", "Wire", "2026-11-16T00:00:00Z", TEXT, 100)]


def test_verbatim_quote_passes_and_gets_body_offsets():
    g = Generation('Acme said "restated its third-quarter revenue to 3.9 billion dollars" [1].', "m")
    r = check_answer(g, SRC)
    assert r.passed and r.cited == [1]
    q = r.quotes[0]
    assert q.char_start == 100 + TEXT.index("restated") and q.char_end - q.char_start == len(q.text)


def test_altered_quote_fails():
    g = Generation('Acme said "restated its revenue to 4.9 billion dollars" [1].', "m")
    r = check_answer(g, SRC)
    assert not r.passed and r.unverified_quotes


def test_invalid_citation_fails():
    r = check_answer(Generation("Acme restated revenue to 3.9 billion dollars [2].", "m"), SRC)
    assert not r.passed and r.invalid_citations == [2]


def test_unsupported_or_uncited_sentence_fails():
    g = Generation("Acme restated revenue to 3.9 billion dollars [1]. The chief executive resigned in disgrace.", "m")
    r = check_answer(g, SRC)
    assert not r.passed and r.unsupported_sentences == ["The chief executive resigned in disgrace."]
    g2 = Generation("Acme restated revenue [1]. Shareholders sued over fraudulent derivative accounting [1].", "m")
    assert not check_answer(g2, SRC).passed


def test_abstention_passes():
    r = check_answer(Generation("I could not find this in the available articles.", "m"), SRC)
    assert r.passed and r.abstained


def test_provider_quotes_are_rechecked():
    bad = Generation("x [1]", "m", quotes=[Quote(1, "acme#0", "not in the text", 0, 15)])
    assert check_answer(bad, SRC).unverified_quotes == ["not in the text"]
