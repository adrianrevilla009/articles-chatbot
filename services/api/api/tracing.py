"""OpenTelemetry traces and Langfuse scores.

One trace per question: a root span ``ask`` with the outcome, and one child span per model call with
model, tokens, cost and time to first token. Export is off unless configured:

- LANGFUSE_HOST + LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY: traces go to Langfuse's OTLP endpoint,
  and user signals (thumbs, no answer, rephrased, escalated) become Langfuse scores.
- OTEL_EXPORTER_OTLP_ENDPOINT: any other OTLP/HTTP backend. Both can be on.

Prometheus stays the source of every alert, so a missing or failing trace backend loses detail, not
monitoring. Question and answer text are left out unless TRACE_CONTENT=true (PII is scrubbed first).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone

import httpx
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

log = logging.getLogger("api.tracing")


def trace_id_for(request_id: str) -> str:
    """32-hex trace id derived from the request id, so feedback that only knows the request id can
    be attached to the right trace.
    """
    return hashlib.sha256(request_id.encode()).hexdigest()[:32]


class Tracing:
    """Exports traces and scores. Every method is a no-op when nothing is configured."""
    def __init__(self, processors=(), langfuse: httpx.AsyncClient | None = None, content: bool = False):
        self.provider = None
        if processors:
            self.provider = TracerProvider(resource=Resource.create({"service.name": "articles-chatbot-api"}))
            for p in processors:
                self.provider.add_span_processor(p)
        self.langfuse = langfuse
        self.content = content
        self._tasks: set[asyncio.Task] = set()

    @classmethod
    def from_env(cls) -> Tracing:
        """Build from the environment variables in the module docstring."""
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        processors, langfuse = [], None
        host, pub, sec = (os.getenv(f"LANGFUSE_{k}") for k in ("HOST", "PUBLIC_KEY", "SECRET_KEY"))
        if host and pub and sec:
            auth = "Basic " + base64.b64encode(f"{pub}:{sec}".encode()).decode()
            processors.append(BatchSpanProcessor(OTLPSpanExporter(
                endpoint=f"{host.rstrip('/')}/api/public/otel/v1/traces",
                headers={"Authorization": auth, "x-langfuse-ingestion-version": "4"})))
            langfuse = httpx.AsyncClient(base_url=host, headers={"Authorization": auth}, timeout=5.0)
        if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
            processors.append(BatchSpanProcessor(OTLPSpanExporter()))
        return cls(processors, langfuse, os.getenv("TRACE_CONTENT", "false").lower() == "true")

    def record_ask(self, out: dict, question: str, consumer: str | None, session_id: str | None) -> None:
        """Export the trace of one finished question."""
        if not self.provider:
            return
        timings = out.get("timings_ms", {})
        end = time.time_ns()
        start = end - int(timings.get("total", 0) * 1e6)
        tracer = self.provider.get_tracer("api")
        # A remote parent fixes the trace id; the root span below is marked as the trace's root.
        parent = SpanContext(int(trace_id_for(out["request_id"]), 16), int(trace_id_for(out["request_id"])[:16], 16),
                             is_remote=True, trace_flags=TraceFlags(TraceFlags.SAMPLED))
        attrs = {
            "langfuse.internal.as_root": True, "langfuse.trace.name": "ask", "request.id": out["request_id"],
            "ask.mode": out["mode"], "ask.cache": out["cache"], "ask.route": out["preprocess"]["route"],
            "user.id": consumer, "session.id": session_id,
            "ask.citations": [c["article_id"] for c in out.get("citations", [])],
            **{f"ask.{k}_ms": v for k, v in timings.items()},
        }
        if self.content:
            attrs |= {"langfuse.observation.input": question, "langfuse.observation.output": out["answer"]}
        root = tracer.start_span("ask", trace.set_span_in_context(NonRecordingSpan(parent)), start_time=start,
                                 attributes={k: v for k, v in attrs.items() if v is not None})
        ctx = trace.set_span_in_context(root)
        gen_ms = timings.get("generate", 0)
        for a in out.get("attempts", []):
            usage, cost = a.get("usage") or {}, a.get("cost_eur")
            ga = {"langfuse.observation.type": "generation", "gen_ai.request.model": a["model"],
                  "llm.slot": a["slot"], "llm.outcome": a["outcome"],
                  "gen_ai.usage.input_tokens": usage.get("prompt_tokens"),
                  "gen_ai.usage.output_tokens": usage.get("completion_tokens"),
                  "llm.cost_eur": cost}
            if cost is not None:
                ga["langfuse.observation.cost_details"] = json.dumps({"total": cost})
            if "first_token" in timings and a["outcome"] == "ok":
                first = datetime.fromtimestamp(start / 1e9 + timings["first_token"] / 1000, timezone.utc)
                ga["langfuse.observation.completion_start_time"] = json.dumps(first.isoformat())
                ga["gen_ai.server.time_to_first_token"] = timings["first_token"] / 1000
            s = tracer.start_span("generate", ctx, start_time=end - int(gen_ms * 1e6),
                                  attributes={k: v for k, v in ga.items() if v is not None})
            s.end(end)
        root.end(end)

    def score(self, request_id: str, name: str, value: float, comment: str | None = None) -> None:
        """Attach a score to a request's trace, in the background: Langfuse being slow or down must
        not slow down or fail a user request.
        """
        if not self.langfuse:
            return
        body = {"traceId": trace_id_for(request_id), "name": name, "value": value, "dataType": "NUMERIC"}
        if comment:
            body["comment"] = comment
        task = asyncio.get_running_loop().create_task(self._send(body))
        self._tasks.add(task)  # keep a reference, or the task may be garbage-collected
        task.add_done_callback(self._tasks.discard)

    async def _send(self, body: dict) -> None:
        try:
            (await self.langfuse.post("/api/public/scores", json=body)).raise_for_status()
        except httpx.HTTPError as e:
            log.warning("langfuse score dropped: %r", e)

    async def close(self) -> None:
        """Flush what is pending on shutdown."""
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        if self.langfuse:
            await self.langfuse.aclose()
        if self.provider:
            await asyncio.to_thread(self.provider.shutdown)
