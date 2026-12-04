import json

from shared.corpus import load_corpus


def test_synthetic_corpus_has_supersedes_pairs(corpus):
    ids = {a.id for a in corpus}
    pairs = [(a.id, old) for a in corpus for old in a.supersedes]
    assert len(pairs) >= 3
    assert all(old in ids for _, old in pairs)
    by_id = {a.id: a for a in corpus}
    # the newer article really is newer
    assert all(by_id[new].published_at > by_id[old].published_at for new, old in pairs)


def _line(**over):
    base = {"id": "art-1", "title": "Title", "body": "x " * 150, "url": "https://x.org/1", "source": "S",
            "published_at": "2026-01-01T00:00:00Z", "license": "CC0-1.0"}
    base.update(over)
    return json.dumps(base)


def test_detects_bad_lines_duplicates_and_dangling_supersedes(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_text("\n".join([
        _line(),
        _line(),                                         # duplicate id
        _line(id="art-2", published_at="2026-01-01T00:00:00"),  # naive timestamp
        _line(id="art-3", body="too short"),
        _line(id="art-4", supersedes=["missing"]),
        "{not json",
    ]))
    report = load_corpus([f])
    assert [a.id for a in report.articles] == ["art-1", "art-4"]
    text = "\n".join(report.errors)
    assert "duplicate id" in text and "timezone" in text and "supersedes unknown id 'missing'" in text
    assert len(report.errors) == 5
