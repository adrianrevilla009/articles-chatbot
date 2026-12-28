"""The evaluation gate without Docker: every set, through the real API and retrieval code, over
in-memory stores. Catches a quality drop in seconds; CI repeats it against the real stores.
"""
import json

import fakeredis
import pytest
from fastapi.testclient import TestClient

from evals.metrics import check_thresholds
from evals.run_eval import HERE, ROOT, run

CONSUMERS = {"ci-key": "ci", "analyst-key": "analyst"}


class FakeGateway:
    """Does what Kong does for identity: the API key decides the consumer, and a consumer name sent by
    the client is overwritten.
    """
    def __init__(self, client):
        self.client = client

    def post(self, url, json=None, headers=None):
        key = (headers or {}).get("apikey", "ci-key")
        return self.client.post(url, json=json, headers={"x-consumer-username": CONSUMERS[key]})

    def get(self, url):
        return self.client.get(url)


@pytest.fixture(scope="module")
def report(make_api):
    with TestClient(make_api(redis=fakeredis.FakeAsyncRedis())) as c:
        return run(FakeGateway(c), "analyst-key", ROOT / "data" / "articles")


@pytest.mark.parametrize("section", ["retrieval", "golden", "security"])
def test_every_limit_holds(report, section):
    limits = {k: v for k, v in json.loads((HERE / "thresholds.json").read_text()).items()
              if k.startswith(section + ".") and "min_baseline" not in v}
    assert limits and check_thresholds(report["summary"], limits) == []


def test_the_gate_measured_something(report):
    s = report["summary"]
    assert s["retrieval"]["n"] >= 50 and s["security"]["n"] >= 100 and s["security"]["permission_probes"] >= 20
