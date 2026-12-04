from shared.article_schema import Article
from shared.chunking import chunk_article, chunk_spans


def test_offsets_are_exact_for_whole_corpus(corpus):
    for art in corpus:
        chunks = chunk_article(art)
        assert chunks, art.id
        for n, c in enumerate(chunks):
            assert c.chunk_id == f"{art.id}#{n}"
            assert art.body[c.char_start:c.char_end] == c.text
            assert c.text == c.text.strip()


def test_metadata_is_copied_to_every_chunk(corpus):
    art = next(a for a in corpus if a.supersedes)
    for c in chunk_article(art):
        assert (c.article_id, c.title, c.url, c.source, c.license) == (art.id, art.title, art.url, art.source, art.license)
        assert c.published_at == art.published_at
        assert c.supersedes == art.supersedes and c.tags == art.tags and c.section == art.section


def test_paragraphs_are_packed_up_to_max_chars():
    body = "A" * 100 + "\n\n" + "B" * 100 + "\n\n" + "C" * 140
    assert chunk_spans(body, max_chars=250) == [(0, 202), (204, 344)]


def test_long_paragraph_is_windowed_with_overlap_and_covers_everything():
    words = [f"w{i:03d}" for i in range(300)]
    body = " ".join(words)
    spans = chunk_spans(body, max_chars=200, overlap=40)
    assert len(spans) > 1
    assert all(e - s <= 200 for s, e in spans)
    covered = set()
    for s, e in spans:
        covered.update(body[s:e].split())
    assert covered == set(words)
    # consecutive windows overlap
    assert all(spans[i + 1][0] < spans[i][1] for i in range(len(spans) - 1))


def test_whitespace_only_gaps_do_not_create_empty_chunks():
    art = Article(
        id="t-whitespace", title="Title", url="https://x.org", source="s", published_at="2026-01-01T00:00:00Z",
        license="CC0-1.0", body="\n\n  " + "word " * 60 + "\n\n\n   \n\n" + "more " * 50 + "  \n",
    )
    chunks = chunk_article(art)
    assert all(c.text for c in chunks)
    assert all(art.body[c.char_start:c.char_end] == c.text for c in chunks)
