"""Prometheus metrics, JSON logs and the per-request trace event.

GET /metrics on the API (and the retrieval service) is scraped by Prometheus when the
`observability` Compose profile is on; Grafana shows the dashboard in observability/grafana.
"""
from __future__ import annotations

import json
import logging
import time

from prometheus_client import Counter, Gauge, Histogram

ASK_REQUESTS = Counter("ask_requests_total", "Answered /v1/ask requests", ["mode", "cache", "route"])
ASK_BLOCKED = Counter("ask_blocked_total", "Requests blocked by the injection screen")
STAGE_SECONDS = Histogram("ask_stage_seconds", "Time per pipeline stage", ["stage"],
                          buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120))
LLM_ATTEMPTS = Counter("llm_attempts_total", "Model calls by outcome", ["slot", "model", "outcome"])
GATE_RESULTS = Counter("postprocess_gate_total", "Faithfulness gate verdicts", ["passed"])
BREAKER_STATE = Gauge("llm_breaker_state", "0 closed, 1 half-open, 2 open", ["slot"])
RESEARCH_JOBS = Counter("research_jobs_total", "Research jobs by final status", ["status"])
EVENTS_DROPPED = Gauge("events_dropped", "Trace/feedback events that could not be published")

_STATE = {"closed": 0, "half_open": 1, "open": 2}


def observe_ask(out: dict, router_status: dict) -> None:
    """Update the Prometheus metrics from one finished /v1/ask response."""
    ASK_REQUESTS.labels(out.get("mode", "?"), out.get("cache", "?"), out.get("preprocess", {}).get("route", "?")).inc()
    for stage, ms in out.get("timings_ms", {}).items():
        STAGE_SECONDS.labels(stage).observe(ms / 1000)
    for a in out.get("attempts", []):
        LLM_ATTEMPTS.labels(a["slot"], a["model"], a["outcome"]).inc()
    if out.get("postprocess") is not None:
        GATE_RESULTS.labels(str(out["postprocess"]["passed"]).lower()).inc()
    for slot, st in router_status.items():
        BREAKER_STATE.labels(slot).set(_STATE.get(st["state"], -1))


def trace_event(out: dict) -> dict:
    """What goes to the `traces` topic: no answer text, the question only in its PII-scrubbed form."""
    return {
        "ts": time.time(),
        "request_id": out.get("request_id"),
        "mode": out.get("mode"),
        "cache": out.get("cache"),
        "route": out.get("preprocess", {}).get("route"),
        "pii_redacted": out.get("preprocess", {}).get("pii_redacted"),
        "model": out.get("model"),
        "attempts": out.get("attempts", []),
        "faithfulness": (out.get("postprocess") or {}).get("faithfulness"),
        "citations": [c["article_id"] for c in out.get("citations", [])],
        "quarantined": list(out.get("retrieval", {}).get("quarantined", {})),
        "timings_ms": out.get("timings_ms"),
    }


class JsonFormatter(logging.Formatter):
    """Log formatter that writes one JSON object per line, which log tools can parse without
    regexes.
    """
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": round(record.created, 3), "level": record.levelname, "logger": record.name,
                   "msg": record.getMessage()}
        for key in ("request_id", "event"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def setup_logging() -> None:
    """Send all logs through JsonFormatter at INFO level, and quiet httpx's per-request logs."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
