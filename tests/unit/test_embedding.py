import math

from shared.embedding import HashingEmbedder, tokenize


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder()
    a1, a2 = e.embed(["Acme third-quarter revenue"]), HashingEmbedder().embed(["Acme third-quarter revenue"])
    assert a1 == a2
    assert len(a1[0]) == 384
    assert math.isclose(dot(a1[0], a1[0]), 1.0, rel_tol=1e-9)


def test_related_text_scores_higher_than_unrelated():
    e = HashingEmbedder()
    q, rel, unrel = e.embed(["Acme quarterly revenue", "Acme reported revenue for the quarter", "Wind farm delay"])
    assert dot(q, rel) > dot(q, unrel)


def test_tokenize_drops_stopwords_and_keeps_numbers():
    assert tokenize("What was the 4.2 billion revenue?") == ["4.2", "billion", "revenue"]
