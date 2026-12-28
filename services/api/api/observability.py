"""Prometheus metrics, JSON logs and the per-request trace event.

GET /metrics on the API (and the retrieval service) is scraped by Prometheus when the
`observability` Compose profile is on; Grafana shows the dashboard in observability/grafana and
observability/rules turns these metrics into the limits and alerts listed in docs/EVALUATION.md.
"""
from __future__ import annotations

import json
import logging
import time

from prometheus_client import Counter, Gauge, Histogram

_SECONDS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 10, 20, 30, 60, 120)

ASK_REQUESTS = Counter("ask_requests_total", "Answered /v1/ask requests", ["mode", "cache", "route"])
ASK_FINISHED = Counter("ask_finished_total", "All questions received, by how they ended", ["outcome"])
ASK_BLOCKED = Counter("ask_blocked_total", "Requests blocked by the injection screen")
ASK_SECONDS = Histogram("ask_request_seconds", "Time from question to complete answer", buckets=_SECONDS)
ASK_TTFT_SECONDS = Histogram("ask_ttft_seconds", "Time from question to first streamed token", buckets=_SECONDS)
STAGE_SECONDS = Histogram("ask_stage_seconds", "Time per pipeline stage", ["stage"], buckets=_SECONDS)
ASK_TIMEOUTS = Counter("ask_timeouts_total", "Questions in which a model or the retrieval service timed out")
ASK_GENERATED = Counter("ask_generations_total", "Questions that needed a model (not served from cache)")
ASK_FALLBACKS = Counter("ask_fallbacks_total", "Questions whose first-choice model did not answer")
LLM_ATTEMPTS = Counter("llm_attempts_total", "Model calls by outcome", ["slot", "model", "outcome"])
LLM_TOKENS = Counter("llm_tokens_total", "Tokens by model and direction", ["model", "kind"])
ASK_TOKENS = Histogram("ask_tokens", "Tokens per question, prompt and completion, all model calls",
                       buckets=(0, 100, 250, 500, 1000, 2000, 4000, 8000, 16000))
ASK_COST = Histogram("ask_cost_eur", "Model cost per question in euros, all model calls",
                     buckets=(0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5))
COST_UNKNOWN = Counter("ask_cost_unknown_total", "Questions answered by a model without a configured price")
GATE_RESULTS = Counter("postprocess_gate_total", "Faithfulness gate verdicts", ["passed"])
FAITHFULNESS = Histogram("ask_faithfulness", "Lexical faithfulness score of generated answers",
                         buckets=(0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0))
INVALID_CITATIONS = Counter("ask_invalid_citations_total", "Rejected answers that cited a source that does not exist")
QUARANTINED = Counter("ask_quarantined_chunks_total", "Retrieved chunks kept from the model as suspicious")
PII_REDACTED = Counter("pii_redacted_total", "Personal data removed before it was used", ["where", "kind"])
PII_LEAKS = Counter("pii_leaks_total", "Finished answers that still contained personal data (redacted before sending)")
FEEDBACK = Counter("feedback_total", "User ratings", ["rating"])
ESCALATIONS = Counter("escalations_total", "Questions the user passed to a person")
SESSION_QUESTIONS = Counter("ask_session_questions_total", "Questions that carried a session id")
REPHRASED = Counter("ask_rephrased_total", "Questions that repeat the previous one of the same session")
BREAKER_STATE = Gauge("llm_breaker_state", "0 closed, 1 half-open, 2 open", ["slot"])
RESEARCH_JOBS = Counter("research_jobs_total", "Research jobs by final status", ["status"])
EVENTS_DROPPED = Gauge("events_dropped", "Trace/feedback events that could not be published")

_STATE = {"closed": 0, "half_open": 1, "open": 2}
_NOT_STAGES = ("total", "first_token")

# Create every label value at zero. A series that first appears at 1 has no increase for Prometheus
# to see, so the first error after a restart would otherwise be invisible to the alerts.
for _o in ("ok", "blocked", "error"):
    ASK_FINISHED.labels(_o)
for _r in ("up", "down", "neutral"):
    FEEDBACK.labels(_r)
for _p in ("true", "false"):
    GATE_RESULTS.labels(_p)


def watch_breakers(router) -> None:
    """Read breaker states at scrape time. Setting them after each request would leave a tripped
    breaker looking closed until the next question arrives.
    """
    for slot, breaker in router.breakers.items():
        BREAKER_STATE.labels(slot).set_function(lambda b=breaker: _STATE.get(b.state, -1))


def observe_ask(out: dict, use_cache: bool = True) -> None:
    """Update the Prometheus metrics from one finished question."""
    timings = out.get("timings_ms", {})
    # Evaluation runs switch the cache off; counting them as misses would distort the hit rate.
    cache = out.get("cache", "?") if use_cache else "bypass"
    ASK_FINISHED.labels("ok").inc()
    ASK_REQUESTS.labels(out.get("mode", "?"), cache, out.get("preprocess", {}).get("route", "?")).inc()
    ASK_SECONDS.observe(timings.get("total", 0) / 1000)
    if "first_token" in timings:
        ASK_TTFT_SECONDS.observe(timings["first_token"] / 1000)
    for stage, ms in timings.items():
        if stage not in _NOT_STAGES:
            STAGE_SECONDS.labels(stage).observe(ms / 1000)
    QUARANTINED.inc(len(out.get("retrieval", {}).get("quarantined", {})))
    for kind in out.get("preprocess", {}).get("pii_redacted", []):
        PII_REDACTED.labels("question", kind).inc()
    if out.get("cache") != "miss":
        return  # a cache hit repeats a stored answer: no model ran and no gate was evaluated

    attempts = out.get("attempts", [])
    for a in attempts:
        LLM_ATTEMPTS.labels(a["slot"], a["model"], a["outcome"]).inc()
        for kind, n in (a.get("usage") or {}).items():
            LLM_TOKENS.labels(a["model"], kind.removesuffix("_tokens")).inc(n)
    if attempts:
        ASK_GENERATED.inc()
        if attempts[0]["outcome"] != "ok":
            ASK_FALLBACKS.inc()
        if any(a["outcome"] == "timeout" for a in attempts):
            ASK_TIMEOUTS.inc()
    if attempts and (usage := out.get("usage")):
        ASK_TOKENS.observe(usage["prompt_tokens"] + usage["completion_tokens"])
        if usage["cost_eur"] is None:
            COST_UNKNOWN.inc()
        else:
            ASK_COST.observe(usage["cost_eur"])
    if (check := out.get("postprocess")) is not None:
        GATE_RESULTS.labels(str(check["passed"]).lower()).inc()
        if not check["abstained"]:
            FAITHFULNESS.observe(check["faithfulness"])
        if check["invalid_citations"]:
            INVALID_CITATIONS.inc()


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
        "usage": out.get("usage"),
        "rephrased": out.get("rephrased"),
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
