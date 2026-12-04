import asyncio

from api.llm import MockLLM, Source, build_prompt

from shared.chunking import chunk_article


def sources_for(corpus, *ids):
    by_id = {a.id: a for a in corpus}
    out, n = [], 1
    for aid in ids:
        a = by_id[aid]
        c = chunk_article(a)[0]
        sup = [x.id for x in corpus if aid in x.supersedes]
        out.append(Source(n, aid, c.chunk_id, a.title, a.source, a.published_at.isoformat(), c.text, c.char_start, sup))
        n += 1
    return out, by_id


def test_mock_quotes_are_verbatim_spans_of_the_article_body(corpus):
    srcs, by_id = sources_for(corpus, "quanta-chips-x9-launch", "vexa-ev-recall")
    gen = asyncio.run(MockLLM().generate("How much memory does the X9 have?", srcs))
    assert gen.quotes and "[1]" in gen.text
    for q in gen.quotes:
        body = by_id[srcs[q.n - 1].article_id].body
        assert body[q.char_start:q.char_end] == q.text
        assert q.text in gen.text


def test_mock_skips_a_source_whose_superseder_is_present(corpus):
    srcs, _ = sources_for(corpus, "example-acme-q3-2026", "acme-q3-2026-restatement")
    gen = asyncio.run(MockLLM().generate("What was Acme third-quarter revenue?", srcs))
    assert [q.n for q in gen.quotes] == [2]
    assert "3.9 billion" in gen.text


def test_mock_says_so_when_there_are_no_sources():
    gen = asyncio.run(MockLLM().generate("anything", []))
    assert gen.quotes == [] and "could not find" in gen.text


def test_prompt_marks_superseded_sources(corpus):
    srcs, _ = sources_for(corpus, "example-acme-q3-2026")
    p = build_prompt("q?", srcs)
    assert "[1] Acme Corp beats" in p and "superseded by acme-q3-2026-restatement" in p
