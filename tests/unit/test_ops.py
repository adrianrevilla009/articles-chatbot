"""The operations limits are written in three places (alerts, CI check, dashboard): keep them equal."""
import json
import re

import pytest
import yaml

from evals.ops_check import check
from evals.run_eval import HERE, ROOT

CONFIG = json.loads((HERE / "ops_thresholds.json").read_text())
RULES = ROOT / "observability" / "rules"


def rules(name):
    return [r for g in yaml.safe_load((RULES / name).read_text())["groups"] for r in g["rules"]]


ALERTS = {r["alert"]: r["expr"] for r in rules("alerts.yml")}
RECORDS = {r["record"] for r in rules("recording.yml")}


@pytest.mark.parametrize("metric", [m for m in CONFIG["limits"] if ":" in m])
def test_ci_limits_match_the_alerts(metric):
    (op, limit), = CONFIG["limits"][metric].items()
    sign = {"max": ">", "min": "<"}[op]
    found = [m.group(1) for e in ALERTS.values() for m in re.finditer(re.escape(f"{metric} {sign} ") + r"([\d.]+)", e)]
    assert [float(x) for x in found] == [limit]


def test_every_recorded_metric_used_anywhere_exists():
    dashboard = (ROOT / "observability/grafana/dashboards/articles-chatbot.json").read_text()
    used = set(re.findall(r"\b(?:ask|gateway|ingest|judge):\w+:\w+", dashboard + " ".join(ALERTS.values())
                          + json.dumps(CONFIG)))
    assert used <= RECORDS


def test_every_alert_says_what_to_do():
    for r in rules("alerts.yml"):
        assert r["labels"]["severity"] in ("page", "ticket") and r["annotations"]["summary"] and r["annotations"]["action"]


def test_check_reports_breaches_and_gaps():
    limits = {"a": {"max": 1}, "b": {"min": 0.2}, "c": {}, "d": {"max": 1}}
    assert check({"a": 1, "b": 0.5, "c": 9, "d": 0}, limits) == []
    assert check({"a": 2, "b": 0.1, "c": None}, limits) == ["a = 2 > max 1", "b = 0.1 < min 0.2", "c: not measured",
                                                            "d: not measured"]
