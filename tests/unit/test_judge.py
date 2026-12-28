"""The parts of the judge scripts that need no model: limits, sampling and agreement with people."""
import asyncio
from collections import Counter

import pytest

from evals.judge_agreement import agreement, export
from evals.judge_eval import METRICS, check, pick, summarize
from evals.online_judge import handle

LIMITS = {m: 0.8 for m in METRICS}


def row(i, **scores):
    return {"id": f"q{i}", "question": "q", "answer": "a", "reference": "r", "contexts": ["c"],
            "scores": {m: 0.9 for m in METRICS} | scores}


def test_limits_fail_on_low_scores_and_on_a_broken_judge():
    rows = [row(1), row(2, faithfulness=0.2, completeness=None)]
    s = summarize(rows, {"small": {"model": "ollama:x"}}, {"near_miss_abstention_rate": 1.0})
    assert s["scores"]["faithfulness"] == 0.55 and s["scores"]["near_miss_abstention"] == 1.0
    failures = check(s, LIMITS, len(rows))
    assert failures == ["faithfulness = 0.55 < min 0.8", "completeness: only 1 of 2 answers could be judged"]


def test_near_misses_are_not_judged_with_the_mock_model():
    s = summarize([row(1)], {"small": {"model": "mock-extractive-v1:small"}}, {"near_miss_abstention_rate": 0.0})
    assert "near_miss_abstention" not in s["scores"]


def test_pick_spreads_over_the_set_and_skips_unanswered():
    rows = [{"id": i, "mode": "generated" if i % 2 else "abstained", "reference": "r", "fact_match": True}
            for i in range(20)]
    assert [r["id"] for r in pick(rows, 5)] == [1, 5, 9, 13, 17] and len(pick(rows, None)) == 10


def test_export_puts_judge_fails_first():
    rows = export({"rows": [row(i) for i in range(20)] + [row(99, correctness=0.1)]}, LIMITS, 30)
    assert len(rows) == 30 and rows[0]["id"] == "q99" and rows[0]["judge"] == "fail" and rows[0]["human"] == ""


def test_agreement_and_kappa():
    def label(h, j):
        return {"id": "x", "metric": "m", "human": h, "judge": j}
    out = agreement([label("pass", "pass")] * 6 + [label("fail", "fail")] * 2 + [label("fail", "pass")] * 2
                    + [label("", "pass")])
    assert out["n"] == 10 and out["agreement"] == 0.8 and out["kappa"] == pytest.approx(0.5455)
    assert out["judge_too_lenient"] == 2 and out["judge_too_strict"] == 0
    assert agreement([])["agreement"] is None
    with pytest.raises(SystemExit):
        agreement([label("maybe", "pass")])


def test_online_judge_publishes_scores_and_errors():
    class FakeJudge:
        async def score(self, row, metrics):
            return {"faithfulness": 0.7, "answer_relevancy": None}

    class Metric(Counter):
        def labels(self, name):
            self.name = name
            return self

        def inc(self):
            self[self.name] += 1

        def observe(self, value):
            self[self.name] = value

    class Traces(list):
        def score(self, *args):
            self.append(args)

    scores, errors, tracing = Metric(), Metric(), Traces()
    asyncio.run(handle({"request_id": "r1", "question": "q", "answer": "a", "contexts": []}, FakeJudge(), scores,
                       errors, tracing))
    assert scores == {"faithfulness": 0.7} and errors == {"answer_relevancy": 1}
    assert tracing == [("r1", "faithfulness", 0.7)]
