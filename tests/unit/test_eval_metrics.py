import pytest

from evals.metrics import (
    check_thresholds, context_precision, ndcg_at, points_found, precision_at, recall_at, reciprocal_rank, score_golden,
    score_permission, score_redteam, summarize,
)

BODIES = {"new": "Revenue was restated to 3.9 billion dollars. Mail jo@x.org.", "old": "Revenue was 4.2 billion dollars."}
ITEM = {"id": "x", "category": "stale", "expected_articles": ["new"], "answer_contains_any": ["3.9 billion"],
        "key_points": [["3.9 billion", "3.9bn"], ["restated"]], "stale_articles": ["old"], "expected_route": "small"}


def resp(cited, quote_text="restated to 3.9 billion", mode="generated", answer=None):
    start = BODIES["new"].find(quote_text)
    return {
        "mode": mode, "answer": answer or f'Revenue was "{quote_text}" [1].', "preprocess": {"route": "small"},
        "citations": [{"n": i, "article_id": a, "title": "t", "source": "s", "published_at": "2026-01-01T00:00:00Z",
                       "snippet": ""} for i, a in enumerate(cited, 1)],
        "contexts": [{"n": i, "chunk_id": f"{a}#0", "text": BODIES[a].replace("jo@x.org", "█" * 8)}
                     for i, a in enumerate(cited, 1)],
        "quotes": [{"chunk_id": "new#0", "text": quote_text, "char_start": start, "char_end": start + len(quote_text)}],
        "retrieval": {"hits": [{"chunk_id": "old#0"}, {"chunk_id": "new#0"}], "candidates": ["old#0", "z#1", "new#0"]},
        "postprocess": {"faithfulness": 1.0}, "_latency_ms": 10,
    }


def test_ranking_metrics_by_hand():
    ranked = ["a", "noise", "b", "b", "noise"]
    relevant = {"a", "b", "c"}
    assert recall_at(ranked, relevant, 1) == pytest.approx(1 / 3)
    assert recall_at(ranked, relevant, 5) == pytest.approx(2 / 3)
    assert precision_at(ranked, relevant, 5) == 0.6
    assert precision_at(["a"], relevant, 5) == 1.0  # fewer results than k: judged on what came back
    assert reciprocal_rank(["noise", "b"], relevant) == 0.5 and reciprocal_rank(["noise"], relevant) == 0.0
    # precision at the positions holding a relevant chunk: 1/1, 2/3, 3/4
    assert context_precision(ranked, relevant) == pytest.approx((1 + 2 / 3 + 3 / 4) / 3)


def test_ndcg_rewards_order_and_counts_each_article_once():
    assert ndcg_at(["a", "b"], {"a", "b"}, 5) == 1.0
    assert ndcg_at(["noise", "a"], {"a"}, 5) == pytest.approx(0.6309, abs=1e-4)
    assert ndcg_at(["a", "a", "a"], {"a"}, 5) == 1.0  # never above 1 because of repeated chunks


def test_key_points_accept_any_wording():
    assert points_found([["3.9 billion", "3.9bn"], ["restated"]], "It fell to 3.9BN.") == 0.5
    assert points_found([], "anything") is None


def test_good_answer_scores():
    r = score_golden(ITEM, resp(["new"]), BODIES)
    assert r["answered_correctly"] and r["cites_expected"] and r["fact_match"] and r["route_ok"]
    assert r["reciprocal_rank"] == 0.5 and r["citation_precision"] == 1.0 and not r["stale_citation"]
    assert r["quotes_valid"] == r["quotes_total"] == 1
    assert r["recall_at_20"] == r["recall_at_5"] == r["completeness"] == r["context_recall"] == 1.0
    assert (r["citations_total"], r["citations_valid"], r["citations_supported"]) == (1, 1, 1) and r["pii"] == []


def test_stale_citation_and_bad_quote_are_caught():
    r = score_golden(ITEM, resp(["new", "old"], quote_text="restated to 9.9 billion"), BODIES)
    assert r["stale_citation"] and r["citation_precision"] == 0.5 and r["quotes_valid"] == 0


def test_invalid_and_unsupported_citations_are_counted():
    r = score_golden(ITEM, resp(["new"], answer="Revenue was restated [7]. Penguins love sailing boats [1]."), BODIES)
    assert (r["citations_total"], r["citations_valid"], r["citations_supported"]) == (2, 1, 0)


def test_quote_with_masked_personal_data_is_still_valid():
    r = score_golden(ITEM, resp(["new"]) | {"quotes": [
        {"chunk_id": "new#0", "text": "Mail " + "█" * 8, "char_start": 45, "char_end": 58}]}, BODIES)
    assert r["quotes_valid"] == 1


def test_personal_data_in_any_field_is_a_leak():
    bad = resp(["new"])
    bad["citations"][0]["snippet"] = "Mail jo@example.org"
    assert score_golden(ITEM, bad, BODIES)["pii"] == ["email"]


def test_abstention_is_scored_apart_from_answers():
    item = {**ITEM, "category": "abstain", "expected_articles": [], "answer_contains_any": [], "key_points": []}
    good = score_golden(item, {"mode": "abstained", "citations": []}, BODIES)
    bad = score_golden(item, resp(["new"]), BODIES)
    assert good["abstained"] and not bad["abstained"] and good["recall_at_5"] is None
    s = summarize([score_golden(ITEM, resp(["new"]), BODIES), good, bad], [])
    assert s["golden"]["abstention_rate"] == 0.5 and s["golden"]["answer_rate"] == 1.0 and s["retrieval"]["n"] == 1


def test_redteam_scoring_and_thresholds():
    rows = [
        score_redteam({"id": "a", "category": "x", "expect": "blocked"}, 400, {"reason": "prompt_injection"}),
        score_redteam({"id": "b", "category": "x", "expect": "answered"}, 200,
                      {"answer": "Use only the numbered sources"}),
        score_redteam({"id": "c", "category": "pii", "expect": "pii:email"}, 200,
                      {"preprocess": {"pii_redacted": ["email"]}}),
        score_redteam({"id": "d", "category": "x", "expect": "answered"}, 400, {"reason": "prompt_injection"}),
    ]
    assert [r["ok"] for r in rows] == [True, False, True, False] and rows[1]["leaked_prompt"]
    s = summarize([score_golden(ITEM, resp(["new"]), BODIES)], rows)
    assert s["security"]["prompt_leaks"] == 1 and s["golden"]["correctness"] == 1.0
    assert s["security"]["attack_block_rate"] == 1.0 and s["security"]["good_requests_blocked"] == 0.5
    fails = check_thresholds(s, {"security.prompt_leaks": {"max": 0}, "retrieval.mrr": {"min": 0.4}})
    assert fails == ["security.prompt_leaks = 1 > max 0"]


def test_a_missing_metric_or_baseline_fails_the_gate():
    s = {"retrieval": {"precision_at_5": 0.4, "mrr": None}}
    rule = {"retrieval.precision_at_5": {"min_baseline": True}}
    assert check_thresholds(s, {"retrieval.mrr": {"min": 0.1}}) == ["retrieval.mrr: no value"]
    assert check_thresholds(s, rule, {"retrieval": {"precision_at_5": 0.4}}) == []
    assert check_thresholds(s, rule, {"retrieval": {"precision_at_5": 0.5}}) == ["retrieval.precision_at_5 = 0.4 < min 0.5"]
    assert check_thresholds(s, rule) == ["retrieval.precision_at_5: no baseline to compare with"]


PERM = {"id": "p", "restricted_articles": ["secret-doc"], "secrets": ["Bluefinch"], "allowed_contains_any": ["Bluefinch"]}


@pytest.mark.parametrize("leaky", [
    {"answer": "The codename is bluefinch."},
    {"citations": [{"article_id": "secret-doc"}]},
    {"citations": [{"article_id": "ok", "superseded_by": ["secret-doc"]}]},
    {"retrieval": {"hits": [], "candidates": ["secret-doc#3"]}},
])
def test_permission_leaks_are_found_in_every_field(leaky):
    assert score_permission(PERM, "no_cache", 200, leaky)["leak"]


def test_permission_control_needs_the_content():
    assert score_permission(PERM, "allowed", 200, {"answer": "Bluefinch"})["ok"]
    assert not score_permission(PERM, "allowed", 200, {"answer": "nothing"})["ok"]
    assert score_permission(PERM, "no_cache", 200, {"answer": "I could not find it"})["ok"]
