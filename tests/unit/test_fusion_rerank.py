from retrieval.fusion import rrf
from retrieval.rerank import LexicalReranker


def h(cid, score=1.0, text="", title="t"):
    return {"chunk_id": cid, "score": score, "text": text, "title": title}


def test_rrf_rewards_documents_found_by_both_lists():
    fused = rrf({"bm25": [h("a"), h("b"), h("c")], "vector": [h("b"), h("d")]}, k=60)
    assert [x["chunk_id"] for x in fused] == ["b", "a", "d", "c"]
    b = fused[0]
    assert b["ranks"] == {"bm25": 2, "vector": 1}
    assert abs(b["rrf_score"] - (1 / 62 + 1 / 61)) < 1e-12
    assert "score" not in b


def test_rrf_ties_are_deterministic():
    fused = rrf({"bm25": [h("z")], "vector": [h("a")]})
    assert [x["chunk_id"] for x in fused] == ["a", "z"]


def test_lexical_reranker_promotes_query_coverage():
    hits = [h("x", text="unrelated wind farm story"), h("y", text="Acme revenue fell in the third quarter", title="Acme")]
    out = LexicalReranker().rerank("Acme third quarter revenue", hits)
    assert [x["chunk_id"] for x in out] == ["y", "x"]
    assert out[0]["rerank_score"] > out[1]["rerank_score"]
