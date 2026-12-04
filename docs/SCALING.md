# Operations and scaling

## Observability

| Signal | Where | What it answers |
|---|---|---|
| Metrics | `GET /metrics/` on the API and retrieval service; Prometheus + Grafana with `make observability` | request rate by mode, cache hit ratio, p95 per stage, model calls by outcome, breaker states, gate failures, degraded answers |
| Trace events | Kafka topic `traces`, one per `/v1/ask` | the full story of one request: route, every model attempt, timings, citations, quarantined chunks. The question is stored PII-scrubbed; the answer text is not stored. |
| Feedback | Kafka topic `feedback` via `POST /v1/feedback` | thumbs up/down keyed by `request_id`, joinable with `traces` |
| Logs | stdout, JSON, one line per event | errors and warnings, with logger name |
| Request id | `X-Request-ID` set by Kong, echoed in every response, forwarded to retrieval | ties gateway logs, API response, trace event and feedback together |

Grafana (`http://localhost:3000`, dashboard "articles-chatbot") is provisioned from
`observability/grafana`. The `observability` profile adds about 300 MB; leave it off on a small laptop.

**Why Kafka events instead of OpenTelemetry tracing?** The pipeline is one process plus one hop to
retrieval, so a per-request event with stage timings answers the same questions as a span tree, and
it doubles as a dataset: low-rated or degraded traces are the next golden-set items. OpenTelemetry
becomes worth its setup once the LLM gateway or the stages run as separate services.

## Load test

`make loadtest` runs k6 (`loadtest/ask.js`) through Kong: arrival rate ramps from 5 to 40
requests/s over 80 s, 70% repeated questions (cache hits) and 30% unique (full pipeline).

Measured in the 4-CPU build workspace with the mock models (one replica of every service):

| Metric | Value |
|---|---|
| Requests | 2,249 in 80 s (28 req/s average, 40 req/s peak) |
| Errors | 1 (0.04%), a client-side connection error; every request that reached Kong returned 200 |
| Latency p50 / p90 / p95 / max | 5.6 ms / 31 ms / 34 ms / 204 ms |

What this does and does not show: with the mock, the model costs nothing, so these numbers are the
overhead of the system itself (gateway, preprocess, cache, two searches, fusion, rerank,
postprocess). With real models the model dominates: a 7B model on a laptop CPU takes 20 to 60 s per
answer and handles one request at a time, so throughput becomes a model-serving question (below).
Run the same script against your `.env` setup and compare.

## What scales how

| Component | State | How to scale | Watch out for |
|---|---|---|---|
| Kong | config file only (DB-less) | more replicas behind a load balancer | `local` rate-limit counters become per-node: switch the plugin to the `redis` policy |
| API | stateless except circuit breakers (per process) | replicas; `uvicorn --workers N` | breaker state per replica means each one trips on its own; move it to Redis if that matters |
| Retrieval service | stateless | replicas | CPU-bound on embedding when a real embedder runs in-process; use Ollama or a dedicated embedding server |
| OpenSearch | index | shards for size, replicas for read throughput and availability | single node here, security plugin off; turn it on and use 3 nodes in production |
| Qdrant | collection | replicas, sharding; quantization to cut RAM | vector size fixed per collection: changing the embedder means a new collection and a re-index |
| Redis | cache, job state | managed Redis with replicas | cache is LRU and fail-open; job state is not: losing Redis loses in-flight research jobs |
| Redpanda | topics | more brokers; partitions bound consumer parallelism | `articles.raw` and `research.jobs` have 3 partitions: at most 3 busy workers each |
| Ingestion worker | consumer group | up to 3 replicas | one article at a time with `refresh=wait_for` is about 1 article/s per worker; batch bulk requests across articles for a large corpus |
| Research worker | consumer group | up to 3 replicas | each job makes 1 + n + 1 model calls; cap with `max_subquestions` |
| Small model (Ollama) | model in RAM/VRAM | GPU; several Ollama instances behind a load balancer; vLLM for batching | one CPU request at a time; the breaker and the fallback chain protect latency when it saturates |
| Big model (hosted) | none | provider rate limits | cost per token; the cache and routing exist to keep most traffic off it |

## Cost and latency levers, in order

1. **Cache.** An exact or semantic hit skips retrieval and the model. Keyed by corpus version, so it
   is safe to keep on.
2. **Routing.** Lookups go to the small local model; only reasoning questions reach the hosted one.
   `route_accuracy` in the eval tells you whether the rules still fit the traffic.
3. **Fewer, better chunks.** `k=5` sources of up to 500 characters keep prompts small. Raising `k`
   raises cost linearly and rarely helps the answer.
4. **Effort.** The big model runs at `effort=low`; raise it per route only if the eval shows a gain.
5. **Streaming.** Does not reduce cost, but the first token arrives in seconds even when the full
   answer takes much longer.

## Async research jobs

`POST /v1/research` returns `202` with a job id at once; the research worker picks the job from
Kafka, runs planner, researchers, critic and writer, and stores progress in Redis
(`GET /v1/research/{id}`, 24 h TTL). Research takes many model calls, so it must not hold an HTTP
connection or a gateway timeout open. The agents run in a fixed order chosen by code rather than an
open-ended loop where a model picks the next step: bounded cost (1 + n + 1 calls), reproducible
runs, and every finding goes through the same `/v1/ask` checks as a chat answer. The trade-off is
flexibility: it cannot decide to search again when a finding is weak. That would be the next step,
with a budget on calls.
