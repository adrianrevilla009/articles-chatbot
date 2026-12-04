# Architecture

## The 11 components (our reading)

The project doc's architecture diagram ("request flow and stores, 11 components") did not come
through, so the list below is inferred from the doc's text: the phase scopes, the decisions, and
the sentence *"A cache hit returns at the cache. On a miss the request retrieves, generates through
the small or big model, and is checked before it leaves. If the model provider is down, the answer
degrades to the retrieved sources without a generated summary."* Correct it if the diagram says otherwise.

| # | Component | Role | Where |
|---|---|---|---|
| 1 | **Gateway** (Kong, DB-less) | API keys, rate limits, request ids, payload size limit, WebSocket upgrade | `gateway/kong.yml` |
| 2 | **API** (FastAPI) | Public `/v1/ask` and `/v1/ws/ask`; runs the pipeline | `services/api/api/app.py`, `pipeline.py` |
| 3 | **Preprocess** | PII scrub, prompt-injection screen, difficulty router (small vs big) | `services/api/api/preprocess.py` |
| 4 | **Cache** (Redis) | Exact and semantic answer cache, invalidated by corpus version; a hit returns here | `services/api/api/cache.py` |
| 5 | **Retrieval service** | Embeds the query, searches both stores, RRF fusion, rerank, supersession lookup | `services/retrieval/` |
| 6 | **OpenSearch** | BM25 over chunks, metadata filters | compose |
| 7 | **Qdrant** | Vector search over chunk embeddings, same filters | compose |
| 8 | **LLM gateway** | One interface over the small (Ollama), big (Anthropic) and mock models; fallback chain, circuit breakers, timeouts | `services/api/api/router.py`, `breaker.py`, `llm/` |
| 9 | **Postprocess** | Citation and verbatim-quote check, faithfulness gate, escalation, degraded mode | `services/api/api/postprocess.py` |
| 10 | **Broker** (Redpanda, Kafka API) | `articles.raw`, `articles.dlq`, `research.jobs`, `feedback`, `traces` | compose |
| 11 | **Ingestion worker** | Consumes articles, validates, chunks, embeds, indexes both stores, bumps the corpus version | `services/ingestion/` |

Components 2, 3, 4, 8 and 9 run in one process (the API service) as separate modules with narrow
interfaces. Splitting the LLM gateway into its own service is a deployment choice, not a code change:
it would sit behind the same `ModelRouter.generate()` call. Keeping them together saves a network hop
and about 250 MB of RAM on a laptop.

## Request flow

```
client
  │  POST /v1/ask  (apikey header)
  ▼
[1] Kong ── key-auth, rate-limiting, correlation-id, request-size-limiting
  │
  ▼
[2] API
  │
[3] preprocess ── injection hit ──► 400 blocked
  │   scrub PII, route small|big
  ▼
[4] cache (Redis) ── exact or semantic hit ──► return cached answer
  │
  │ POST /v1/search  (HTTP/JSON)
  ▼
[5] Retrieval
  ├── BM25 ──────────► [6] OpenSearch
  ├── vector ────────► [7] Qdrant
  ├── RRF fusion (k=60) ── rerank ── superseded_by lookup
  │                                            no hits ──► mode no_sources
  ▼
[8] LLM gateway
  │   route small: small → small_fallback → big
  │   route big:   big → small → small_fallback
  │   each model: skip if not configured or breaker open; timeout, error, refusal → next
  │                                            all failed ──► mode degraded (sources only)
  ▼
[9] postprocess: citations valid, quotes verbatim, sentences supported
  │   fail on small route ──► one retry on the big model
  │   still failing ──► mode degraded (faithfulness_gate)
  ▼
answer + citations + verbatim quotes with offsets ──► stored in cache
```

## Ingestion flow

```
data/articles/*.jsonl
  │  make ingest  (producer validates every line and the corpus as a whole)
  ▼
[10] Redpanda  topic articles.raw  (key = article id, 3 partitions)
  │
  ▼
[11] Ingestion worker
  ├── validate again (other producers may write to the topic) ──invalid──► articles.dlq (+ error header)
  ├── chunk: paragraphs packed to 500 chars, long paragraphs windowed with 80 char overlap
  ├── embed: title + chunk text
  ├── delete old chunks of the article in both stores, then upsert
  ├── commit offsets after the batch is indexed (at-least-once, idempotent writes)
  └── INCR corpus:version in Redis (invalidates every cached answer)
```

## Decisions made in phase 1

- **Plain HTTP/JSON to the stores.** OpenSearch and Qdrant are called through their REST APIs
  with `httpx` (`shared/stores.py`) instead of their SDKs: fewer dependencies, and the wire format
  is visible when explaining the system. The Kafka side uses `aiokafka`.
- **One embedder setting for both sides.** `EMBEDDER` is read by ingestion and retrieval. The
  default `hashing` embedder is deterministic and needs no model download, which keeps CI and the
  future golden set reproducible. It only captures word overlap. Real semantic search needs
  `EMBEDDER=sentence-transformers:<model>` (see the README for what to fetch).
- **Reranker.** Default `lexical` is deterministic (query-term coverage of chunk and title, plus
  the fused rank as a prior). `RERANKER=cross-encoder:<model>` switches to a real cross-encoder.
- **RRF over score blending.** BM25 scores and cosine similarities live on different scales; RRF
  uses only ranks, so it needs no calibration. `k=60` from the original paper.
- **Supersession is data, not a filter.** Retrieval returns `superseded_by` for every hit (which
  newer articles declare they correct it). The mock LLM skips a source when its superseder is also
  retrieved, and the prompt for real models marks superseded sources. Old articles stay searchable
  so "what did they first report?" still works.
- **Quotes carry offsets into the article body**, not the chunk, so the phase 2 citation check is
  `body[char_start:char_end] == quote`.
- **Re-ingesting an article replaces it.** Chunk ids are stable (`<id>#<n>`) and the worker deletes
  the article's old chunks first, so a shorter new body leaves no orphans.
- **Kong `local` rate-limit policy.** Exact on one node, approximate when Kong is scaled out
  (switch to the `redis` policy then). The demo consumer is limited to 5 req/s and 60 req/min so
  the 429 is easy to show.

## Research flow (phase 4)

```
POST /v1/research ──► Redis job (queued) ──► Kafka research.jobs ──► 202 {job_id}
                                                   │
                                          research worker
                                                   │
   planner ── LLM JSON plan, or the topic + one question per matching article
      │
   researchers ── each sub-question through POST /v1/ask (same checks as chat), 2 at a time
      │
   critic ── reject non-generated findings, flag superseded sources and duplicates
      │
   writer ── brief over the accepted sources (checked by the same gate), or a deterministic list
      │
   Redis job (done, result) ◄── GET /v1/research/{id}
```

## Decisions made in phase 2

- **Routing by rules, not a classifier.** Lookups ("what was X's revenue") go to the small model;
  questions with reasoning cues (why, compare, explain, implications), several parts, or more than
  25 words go to the big model. The reasons are returned in `preprocess.route_reasons`, so a wrong
  route is visible. Phase 3 measures it on the golden set.
- **Fallback chain, not a single fallback.** Each route has an ordered chain over all configured
  models. A model without a key is skipped silently, so the stack works with Ollama only, with an
  API key only, or with neither (mock).
- **Circuit breaker per model** (3 consecutive failures, 30 s open, then one trial call). Without it a
  dead Ollama costs every request a connect timeout. A refusal does not count as a failure.
- **Streaming falls back only before the first token.** Once text has reached the client, switching
  models would splice two answers. After streaming, a failed gate turns the final event into
  `degraded`; the client replaces the streamed text. REST requests also get one escalation to the big
  model; WebSocket requests do not, to keep latency predictable.
- **Faithfulness gate is lexical.** Every sentence must cite a source and share at least half of its
  content words with it, at least 80% of sentences must pass, and every quote must be verbatim.
  Cheap and explainable; phase 3 compares it with Ragas faithfulness.
- **Cache keyed by corpus version.** Any ingestion bumps the version, invalidating everything. Only
  gate-passing answers are stored. Redis errors are logged and skipped (fail open).
- **Prompt injection.** The question is screened with rules (hard rules block, two soft rules
  block). Retrieved text is wrapped in `<source>` tags and the system prompt says it is data, which
  handles indirect injection from articles only as well as the model obeys it; the red-team set in
  phase 3 tests both.
- **PII is scrubbed before anything else** (email, phone, card numbers with a Luhn check, IBAN, IP),
  so it never reaches the cache, the logs or a hosted model.

## Known limits

- English analyzer for every document; `language` is stored but not yet used to pick an analyzer.
- The worker indexes one article at a time with `refresh=wait_for`, roughly one article per second.
  Correct, but slow for a large corpus; batching across articles is a phase 4 item.
- No auth between internal services; only the gateway is exposed beyond localhost.
- Breaker state and rate-limit counters live in one process each; with several API replicas or Kong
  nodes they become per-replica (Redis-backed state is the next step).
- Dev-only settings: OpenSearch security plugin disabled, API keys in `gateway/kong.yml`.
