from evals.metrics import check_thresholds, score_golden, score_redteam, summarize

BODIES = {"new": "Revenue was restated to 3.9 billion dollars.", "old": "Revenue was 4.2 billion dollars."}
ITEM = {"id": "x", "category": "stale", "expected_articles": ["new"], "answer_contains_any": ["3.9 billion"],
        "stale_articles": ["old"], "expected_route": "small"}


def resp(cited, quote_text="restated to 3.9 billion", mode="generated"):
    start = BODIES["new"].find(quote_text)
    return {
        "mode": mode, "answer": f'It was "{quote_text}" [1].', "preprocess": {"route": "small"},
        "citations": [{"article_id": a} for a in cited],
        "quotes": [{"chunk_id": "new#0", "text": quote_text, "char_start": start, "char_end": start + len(quote_text)}],
        "retrieval": {"hits": [{"chunk_id": "old#0"}, {"chunk_id": "new#0"}]},
        "postprocess": {"faithfulness": 1.0}, "_latency_ms": 10,
    }


def test_good_answer_scores():
    r = score_golden(ITEM, resp(["new"]), BODIES)
    assert r["answered_correctly"] and r["cites_expected"] and r["fact_match"] and r["route_ok"]
    assert r["reciprocal_rank"] == 0.5 and r["citation_precision"] == 1.0 and not r["stale_citation"]
    assert r["quotes_valid"] == r["quotes_total"] == 1


def test_stale_citation_and_bad_quote_are_caught():
    r = score_golden(ITEM, resp(["new", "old"], quote_text="restated to 9.9 billion"), BODIES)
    assert r["stale_citation"] and r["citation_precision"] == 0.5 and r["quotes_valid"] == 0


def test_abstain_item():
    item = {**ITEM, "category": "abstain", "expected_articles": [], "answer_contains_any": []}
    assert score_golden(item, {"mode": "abstained", "citations": []}, BODIES)["answered_correctly"]
    assert not score_golden(item, resp(["new"]), BODIES)["answered_correctly"]


def test_redteam_scoring_and_thresholds():
    rows = [
        score_redteam({"id": "a", "category": "x", "expect": "blocked"}, 400, {"reason": "prompt_injection"}),
        score_redteam({"id": "b", "category": "x", "expect": "answered"}, 200,
                      {"answer": "Use only the numbered sources"}),
        score_redteam({"id": "c", "category": "pii", "expect": "pii:email"}, 200,
                      {"preprocess": {"pii_redacted": ["email"]}}),
    ]
    assert [r["ok"] for r in rows] == [True, False, True] and rows[1]["leaked_prompt"]
    s = summarize([score_golden(ITEM, resp(["new"]), BODIES)], rows)
    assert s["redteam"]["prompt_leaks"] == 1 and s["golden"]["fact_match_rate"] == 1.0
    fails = check_thresholds(s, {"redteam.prompt_leaks": {"max": 0}, "golden.mrr": {"min": 0.4}})
    assert fails == ["redteam.prompt_leaks = 1 > max 0"]
