import asyncio
import json

import pytest
from ingestion.pipeline import Indexer, InvalidArticle, prepare

from shared.embedding import HashingEmbedder

from .fakes import FakeOpenSearch, FakeQdrant


def raw(article):
    return json.dumps(article.model_dump(mode="json")).encode()


def test_prepare_chunks_and_embeds(corpus):
    p = prepare(raw(corpus[0]), HashingEmbedder(), 500, 80)
    assert p.chunks and all(c.embedding and len(c.embedding) == 384 for c in p.chunks)


@pytest.mark.parametrize("bad", [b"{not json", b'{"id": "x"}', b"\xff\xfe"])
def test_prepare_rejects_invalid_messages(bad):
    with pytest.raises(InvalidArticle):
        prepare(bad, HashingEmbedder(), 500, 80)


def test_reindexing_replaces_old_chunks(corpus):
    art = next(a for a in corpus if len(a.body) > 1000)
    os_, qd = FakeOpenSearch(), FakeQdrant()
    idx = Indexer(os_, qd)
    asyncio.run(idx.index(prepare(raw(art), HashingEmbedder(), 300, 50)))
    many = len(os_.docs)
    asyncio.run(idx.index(prepare(raw(art), HashingEmbedder(), 2000, 50)))
    assert many > 1 and len(os_.docs) == len(qd.docs) == 1
    assert os_.calls[-2:] == [f"delete:{art.id}", "upsert:1"]


def test_suspicious_documents_are_reported(corpus):
    by_id = {a.id: prepare(raw(a), HashingEmbedder(), 500, 80).suspicious for a in corpus}
    assert [i for i, rules in by_id.items() if rules] == ["larkspur-bank-fine"]
