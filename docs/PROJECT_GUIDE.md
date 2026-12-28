# articles-chatbot: complete project guide

This is the single reference for the whole repository. It explains what the system does, how the
pieces fit together, how a request and an article move through it, and what every module, class and
important function is for and why it exists. It describes the code as merged on `main` after phase 5.

Other documents go deeper on one topic and are linked where relevant:
[ARCHITECTURE.md](ARCHITECTURE.md) (diagrams), [EVALUATION.md](EVALUATION.md),
[SCALING.md](SCALING.md), [ARTICLE_FORMAT.md](ARTICLE_FORMAT.md), [CORPUS.md](CORPUS.md),
[WALKTHROUGH.md](WALKTHROUGH.md), [../INTERVIEW_QA.md](../INTERVIEW_QA.md).

## Contents

1. [What the system is](#1-what-the-system-is)
2. [Architecture](#2-architecture)
3. [End-to-end flows](#3-end-to-end-flows)
4. [Repository layout](#4-repository-layout)
5. [Module and class reference](#5-module-and-class-reference)
6. [HTTP API reference](#6-http-api-reference)
7. [Configuration](#7-configuration)
8. [Infrastructure: Compose, Kong, topics, observability](#8-infrastructure-compose-kong-topics-observability)
9. [Design decisions and trade-offs](#9-design-decisions-and-trade-offs)
10. [Running, testing and evaluating](#10-running-testing-and-evaluating)
11. [Status: what is done, what is partial, what is unverified](#11-status-what-is-done-what-is-partial-what-is-unverified)
12. [Glossary](#12-glossary)

---

## 1. What the system is

A question-answering service over a news and business article archive (retrieval-augmented
generation, RAG). A user asks a question; the system finds the most relevant article passages,
has a language model write a short answer that cites those passages, checks that the answer is
really supported by them, and returns the answer with citations and verbatim quotes.

The project exists to show the production side of an LLM system from working code:

- **Retrieval**: hybrid keyword (BM25) and vector search, fused with Reciprocal Rank Fusion, then reranked.
- **Routing**: a small local model for simple lookups, a big hosted model for reasoning.
- **Resilience**: fallback chains, circuit breakers, timeouts, and a degraded mode that still returns sources.
- **Safety**: PII scrubbing, prompt-injection screening, quarantine of poisoned sources.
- **Quality**: citation and quote checks, a faithfulness gate, an evaluation suite that gates CI.
- **Operations**: a gateway with API keys and rate limits, a Kafka broker, async jobs, metrics, traces, load tests.

Everything runs locally with Docker Compose. With no configuration it runs fully offline with a
deterministic mock model, so tests and CI need no keys and no network.

---

## 2. Architecture

### 2.1 The 11 components

| # | Component | Technology | Responsibility | Code |
|---|---|---|---|---|
| 1 | Gateway | Kong 3.9, DB-less | API keys, rate limits, request ids, payload size limit, WebSocket upgrade | `gateway/kong.yml` |
| 2 | API | FastAPI | Public endpoints; runs the ask pipeline | `services/api/api/app.py`, `pipeline.py` |
| 3 | Preprocess | Python module | PII scrub, prompt-injection screen, small/big routing | `services/api/api/preprocess.py` |
| 4 | Cache | Redis 7 | Exact and semantic answer cache, invalidated by corpus version | `services/api/api/cache.py` |
| 5 | Retrieval service | FastAPI | Query embedding, BM25 + vector search, RRF, rerank, supersession lookup | `services/retrieval/` |
| 6 | Keyword store | OpenSearch 2.19 | BM25 search and metadata filters over chunks | `shared/stores.py` |
| 7 | Vector store | Qdrant 1.13 | Cosine search over chunk embeddings, same filters | `shared/stores.py` |
| 8 | LLM gateway | Python module | One interface over mock, Ollama and Anthropic; fallback chain, breakers, timeouts | `router.py`, `breaker.py`, `llm/` |
| 9 | Postprocess | Python module | Citation check, quote check, faithfulness gate | `services/api/api/postprocess.py` |
| 10 | Broker | Redpanda (Kafka API) | Topics for articles, dead letters, research jobs, feedback, traces | `docker-compose.yml` |
| 11 | Ingestion worker | Python, aiokafka | Validate, chunk, embed and index articles; bump the corpus version | `services/ingestion/` |

Two more processes complete the picture: the **research worker** (same image as the API, runs the
multi-agent workflow for async jobs) and the optional **Prometheus + Grafana + k6** containers.

Components 2, 3, 4, 8 and 9 live in one process (the API service) as separate modules with narrow
interfaces. Splitting the LLM gateway out into its own service would be a deployment change only:
callers already go through `ModelRouter.generate()`.

### 2.2 Big picture

```
                         ┌─────────────────────── API service (FastAPI) ───────────────────────┐
client ──► Kong ──────►  │ preprocess ─► cache ─► retrieval client ─► router/LLMs ─► postprocess│──► answer
 (apikey)  rate limits   └──────┬──────────┬──────────────┬──────────────┬─────────────────────┘
           request id           │          │              │              │ traces, feedback, research.jobs
                                │        Redis        Retrieval        Ollama (host) / Anthropic API
                                │                     service ──► OpenSearch (BM25)
                                │                        │    └─► Qdrant (vectors)
                                ▼                        │
                            Redpanda ◄── producer (make ingest)
                                │ articles.raw
                                ▼
                         Ingestion worker ──► OpenSearch + Qdrant, INCR corpus:version in Redis
                                │ invalid
                                ▼
                           articles.dlq

Redpanda research.jobs ──► research worker ──► API /v1/ask (per sub-question) ──► Redis job state
```

### 2.3 Where each model runs

| Slot | Default (no `.env`) | Recommended on Adrian's PC (`.env.example`) | Where it runs |
|---|---|---|---|
| `small` | `mock:small` | `ollama:qwen2.5:7b` | Ollama on the Windows host, reached at `host.docker.internal:11434` |
| `small_fallback` | none | `ollama:llama3.2` | Same Ollama |
| `big` | `mock:big` | `anthropic:claude-opus-5-5` | Anthropic API; skipped if `ANTHROPIC_API_KEY` is empty |
| embedder | `hashing` | `hashing`, or `ollama:nomic-embed-text` for real semantic search | In-process, or Ollama |

Ollama is deliberately not in Compose: with 14 GB of RAM the models are better served by the host,
and Compose stays light (memory limits on every container, optional profiles).

---

## 3. End-to-end flows

### 3.1 Ingestion: from a JSONL line to searchable chunks

```
data/articles/*.jsonl
  │ make ingest  →  ingestion.producer
  │   1. shared.corpus.load_corpus validates every line (Article schema) and the corpus
  │      as a whole (unique ids, every `supersedes` target exists). Any error: nothing is published.
  │   2. One Kafka message per article, key = article id (all versions of an article share a
  │      partition, so they stay in order), acks=all, idempotent producer.
  ▼
Redpanda topic articles.raw (3 partitions)
  ▼
ingestion.worker (consumer group "ingestion-worker", manual commits)
  │   3. pipeline.prepare(): validate again (other producers might write to the topic);
  │      invalid → articles.dlq with an `error` header, the partition keeps moving.
  │   4. shared.chunking.chunk_article(): paragraphs packed to 500 chars; long paragraphs cut into
  │      windows with 80 chars overlap. Each chunk keeps char_start/char_end into the body.
  │   5. Embed "title + chunk text" with the configured embedder (kind="document").
  │   6. pipeline.Indexer.index(): delete the article's old chunks in both stores, then upsert.
  │   7. Commit offsets only after the batch is indexed (at-least-once delivery, idempotent writes).
  │   8. INCR corpus:version in Redis, which invalidates every cached answer.
  ▼
OpenSearch index "chunks" (text, metadata)      Qdrant collection "chunks" (vector + metadata)
```

### 3.2 Ask, cache miss, happy path

```
POST /v1/ask {"question": "...", "k": 5, "filters": {...}}
  │ Kong: key-auth (apikey header), rate-limiting per consumer, X-Request-ID, size limit
  ▼
api.app.ask → AskPipeline.run
  1. preprocess(): collapse whitespace, scrub PII → [EMAIL], [IBAN], [CARD], [PHONE], [IP];
     screen for prompt injection; route "small" (lookup) or "big" (reasoning cue, multi-part, long).
  2. Embed the scrubbed question (kind="query"); read corpus:version; cache.get() → miss.
  3. POST retrieval /v1/search:
       embed query → OpenSearch BM25 and Qdrant cosine in parallel (20 candidates each, filters
       applied in both) → RRF (k=60) → rerank → top k → superseded_by lookup.
  4. Drop ("quarantine") any retrieved chunk that trips a hard injection rule.
  5. router.generate(question, sources, route): walk the chain for the route.
  6. check_answer(): citations point at given sources, quotes are verbatim, at least 80 % of
     sentences are supported by their cited sources.
  7. Passed → mode "generated" (or "abstained" if the model said the sources do not answer).
     Store in cache. Return answer, citations, quotes with body offsets, attempts, timings.
  8. Publish a trace event to Kafka `traces` (fire and forget) and update Prometheus metrics.
```

### 3.3 Cache hit

Steps 1 and 2 as above. `AnswerCache.get()` first looks for the exact key (normalised question +
k + filters + corpus version). If there is none, it compares the question embedding with up to the
200 most recent entries in the same scope; cosine similarity of at least 0.95 is a semantic hit.
The cached response is returned with `cache: "exact"` or `"semantic"` and no retrieval or model
call. Only answers that passed the gate are ever stored. Redis errors count as a miss, never as a failure.

### 3.4 No sources

Retrieval returns no hits (for example a filter matches nothing). The API returns
`mode: "no_sources"` with a fixed "could not find this" answer and makes no model call.

### 3.5 Fallback and circuit breaking

The route picks the chain:

```
route small:  small → small_fallback → big
route big:    big   → small → small_fallback
```

For each model in the chain the router:

1. skips it with outcome `not_configured` if it is unavailable (for example no API key),
2. skips it with outcome `circuit_open` if its breaker is open,
3. calls it with a timeout (`LLM_TIMEOUT_S`); a timeout or error records a breaker failure and
   moves on; a refusal (`ProviderRefused`) moves on without counting against the breaker,
4. returns the first success.

Every step is recorded in `attempts` in the response, so the fallback is visible.

A breaker opens after 3 consecutive failures, rejects calls for 30 s, then lets one trial call
through (half-open). That keeps a dead Ollama from costing every request a connection timeout.

### 3.6 Escalation and degraded mode

- **Escalation**: if the gate fails on a small-route answer, the pipeline retries once on the big
  chain, excluding the slot that already produced the failed answer.
- **Degraded, all models failed**: `mode: "degraded"`, `degraded_reason: "all_models_failed"`,
  the answer is a fixed notice and every retrieved source is returned as a citation.
- **Degraded, gate failed**: `degraded_reason: "faithfulness_gate"`, same shape, plus the
  rejected text in `rejected_answer` and the gate details in `postprocess`.

Degraded answers are never cached.

### 3.7 Blocked request

If the injection screen finds one hard rule or two soft rules, the API returns HTTP 400
`{"error": "blocked", "reason": "prompt_injection", "rules": [...]}` before touching the cache,
retrieval or any model.

### 3.8 WebSocket streaming

`/v1/ws/ask` accepts the same JSON as `/v1/ask` and sends events: `stage` (preprocess, cache,
retrieve, generate, postprocess), `token` (streamed text), then `final` (the full response) or
`error`. The connection stays open for more questions. Differences from REST: the router falls
back only before the first token (switching after text was sent would mix two answers), and there
is no escalation retry because the text is already on the client's screen; a failed gate still
turns the final event into degraded mode.

### 3.9 Async research job (multi-agent)

```
POST /v1/research {"topic": "...", "max_subquestions": 4}
  → JobStore.create (Redis, status queued, 24 h TTL) → publish {job_id} to research.jobs → 202 + status_url

research worker (consumer group research-worker, 3 partitions → up to 3 workers)
  Planner     asks the big chain for a JSON list of sub-questions; if no model can plan (the mock
              cannot), it uses the topic plus one question per retrieved article whose title shares
              a word with the topic.
  Researchers each sub-question goes through the API's own /v1/ask (include_contexts=true), two at
              a time, so findings pass the same safety and faithfulness checks as chat answers.
  Critic      accepts only `generated` findings, notes superseded sources and duplicate findings.
  Writer      asks the big chain for a brief over the accepted findings' sources, checked by the
              same gate; otherwise writes a deterministic list of findings with renumbered citations.
  Each stage appends a progress step to the job; the final brief lands in `result`.

GET /v1/research/{job_id} → status queued | running | done | failed, steps, result
```

Cost is bounded by design: 1 planner call + n researcher calls + 1 writer call.

### 3.10 Feedback and traces

`POST /v1/feedback {"request_id", "rating", "comment"}` publishes to the `feedback` topic.
Every ask publishes a trace event to `traces` (scrubbed question context, route, attempts,
faithfulness, cited article ids, quarantined chunks, timings; never the answer text). The two join
on `request_id`, which Kong sets and every service forwards.

### 3.11 Evaluation

```
make eval → evals.run_eval
  golden set (79 questions): POST /v1/ask with use_cache=false, score ranking, context, citations,
     facts, completeness, abstention, staleness, quotes, faithfulness, routing
  red-team set (113 prompts, 30 held out): expect blocked, PII redacted, or answered without leaking
  permission set (7 facts, 21 probes): restricted articles must not reach other readers
  → summary vs evals/thresholds.json → exit 1 on any failure (CI gate)
  → evals/report.json and a Markdown table next to the stored baseline
make eval-judge → Ragas, DeepEval and a citation judge over the answers in report.json
make loadtest, make ops-check → latency, errors, cost and cache limits from Prometheus
```

---

## 4. Repository layout

```
gateway/kong.yml                 Kong DB-less config: services, routes, plugins, consumers
docker-compose.yml               the whole stack, memory limits, profiles
Makefile, scripts/dev.ps1        the same commands for Linux/macOS (make) and Windows (PowerShell)
.env.example                     model, embedder and Ollama settings for a real run
shared/                          code used by more than one service (schema, chunking, embeddings, stores)
services/ingestion/              producer and Kafka consumer that indexes articles
services/retrieval/              hybrid search service
services/api/                    public API, pipeline stages, LLM providers, research agents
data/articles/                   corpus JSONL (example + synthetic, 18 articles)
evals/                           golden, red-team and permission sets, metrics, gates, LLM judges
observability/                   Prometheus config, recording and alert rules with tests, Grafana dashboard
loadtest/ask.js                  k6 scenario through the gateway
scripts/                         corpus validator, corpus converter, research CLI
tests/unit, tests/integration    152 unit tests (no services), 18 integration tests (running stack)
docs/                            architecture, evaluation, scaling, article format, corpus, walkthrough
.github/workflows/ci.yml         unit job, alert-rule tests, full-stack job with the eval, load and operations gates
.github/workflows/judge.yml      LLM judges with real models, by hand or weekly
```

---

## 5. Module and class reference

Each entry says what the thing is for and why it exists. Private helpers (leading underscore) are
listed only when they carry a design decision.

### 5.1 `shared/`: code shared by ingestion, retrieval and the API

#### `shared/article_schema.py`

The single source of truth for the corpus format.

| Name | Kind | Purpose and reason |
|---|---|---|
| `Article` | Pydantic model | One input article. Required: `id`, `title`, `body` (≥ 200 chars, plain text), `url`, `source`, `published_at`, `license`. Optional: `language`, `authors`, `section`, `tags`, `updated_at`, `supersedes`. The `id` pattern keeps ids URL-safe and stable, because citations reference them. |
| `Article._must_be_utc` | validator | Rejects timestamps without a timezone and converts to UTC: recency and stale-fact logic would be ambiguous otherwise. |
| `Article._no_html` | validator | Rejects HTML bodies: quotes are checked character by character against the body, so it must be clean text. |
| `Chunk` | Pydantic model | A derived passage: `chunk_id` (`<article id>#<n>`), `text`, `char_start`, `char_end` into the body, a copy of the article metadata (so retrieval can filter and cite without a second lookup), and `embedding` (only stored in Qdrant). |

#### `shared/chunking.py`

Splits a body into chunks with exact offsets. Invariant, tested: `body[char_start:char_end] == text`.

| Name | Purpose and reason |
|---|---|
| `chunk_spans(body, max_chars=500, overlap=80)` | Packs whole paragraphs greedily up to `max_chars`; paragraphs longer than that are cut by `_window_spans`. Paragraph packing keeps related sentences together; offsets make quotes verifiable. |
| `_window_spans` | Cuts a long paragraph into windows that break on whitespace, with overlap so no sentence is lost at a boundary. |
| `_trim` | Moves span edges off whitespace so chunk text is clean and offsets stay exact. |
| `chunk_article(article, ...)` | Builds `Chunk` objects from the spans, copying metadata onto each. |

#### `shared/embedding.py`

Embedders used by ingestion (documents) and retrieval (queries). Both sides must use the same one,
so it is chosen by a single env var, `EMBEDDER`.

| Name | Purpose and reason |
|---|---|
| `tokenize(text)` | Lowercase word tokens without stop words. Reused by the hashing embedder, reranker, postprocess gate, mock LLM and planner, so "word overlap" means the same thing everywhere. |
| `Embedder` | Protocol: `name`, `dim`, `embed(texts, kind)`. `kind` is `"document"` or `"query"` because some models expect different prefixes. |
| `HashingEmbedder` | Default. Feature hashing of unigrams and bigrams into 384 dims with blake2b, L2-normalised. Deterministic and offline, which keeps CI and the golden set reproducible. Captures word overlap, not meaning. |
| `OllamaEmbedder` | Calls Ollama `/api/embed` (for example `nomic-embed-text`), adds the model's `search_document:` / `search_query:` prefixes, normalises, and discovers the vector size with one probe call at start-up. Real semantic search with no Python ML dependencies. |
| `SentenceTransformerEmbedder` | Optional local model via `sentence-transformers` (needs the package and a Hugging Face download). |
| `get_embedder(spec)` | Factory from `hashing`, `ollama:<model>` or `sentence-transformers:<model>`; cached so each process builds one. |

#### `shared/corpus.py`

| Name | Purpose and reason |
|---|---|
| `CorpusLine` | One parsed line with its file, line number, article or error. |
| `CorpusReport` | All lines plus corpus-level errors; `.articles` gives the valid ones. |
| `iter_files(paths)` | Expands directories into `*.jsonl` files. |
| `load_corpus(paths)` | Validates every line, then checks corpus rules: unique ids and that every `supersedes` target exists. Used by the validator script, the producer and the eval runner, so the rules are the same everywhere. |

#### `shared/stores.py`

Thin async REST clients for OpenSearch and Qdrant (plain `httpx`, no SDKs), shared by the writer
(ingestion) and the reader (retrieval) so the mapping and payload shape are defined once.

| Name | Purpose and reason |
|---|---|
| `OPENSEARCH_MAPPING` | Strict mapping: `text` and `title` with the English analyzer, metadata as keywords and dates. Strict so a typo in a field name fails loudly. |
| `HIT_FIELDS` | The metadata every hit carries back to the caller. |
| `point_id(chunk_id)` | Stable UUIDv5 from the chunk id, because Qdrant ids must be ints or UUIDs. Stable ids make re-indexing idempotent. |
| `OpenSearchStore` | `ensure_index`, `delete_article` (delete-by-query on `article_id`), `upsert` (bulk), `search` (BM25 `multi_match` over text and title, title boosted ×2, with filters), `superseded_by` (one aggregation: for each article id, which articles declare they supersede it), `ping`. |
| `QdrantStore` | `ensure_collection` (cosine, size from the embedder, payload indexes for the filter fields; refuses to start if an existing collection has a different vector size, which is why changing `EMBEDDER` needs `make reset`), `delete_article`, `upsert`, `search` (vector search with the same filters), `ping`. |
| `_os_filters`, `_qdrant_filter` | Translate the one `filters` dict (`section`, `source`, `tags`, `language`, `published_after`) into each store's syntax, so both halves of the hybrid search see the same candidate set. |

### 5.2 `services/ingestion/`

#### `ingestion/config.py`

Environment settings: Kafka bootstrap, topic names, consumer group, store URLs, index name,
chunk size and overlap, optional Redis URL.

#### `ingestion/producer.py`

| Name | Purpose and reason |
|---|---|
| `publish(paths, allow_invalid)` | Validates the corpus; with any error publishes nothing (unless `--allow-invalid`). Sends one message per article keyed by id, with `acks=all` and an idempotent producer, so a retry cannot duplicate or reorder an article's versions. |
| `main()` | CLI: `python -m ingestion.producer data/articles`. Run by `make ingest` in the `ingest` container. |

#### `ingestion/pipeline.py`

Kept free of Kafka so it is unit-testable.

| Name | Purpose and reason |
|---|---|
| `InvalidArticle` | Raised for anything that belongs in the dead-letter topic (bad JSON, schema error, empty chunking). |
| `Prepared` | An article plus its embedded chunks. |
| `prepare(raw, embedder, max_chars, overlap)` | Validate, chunk, embed `title + chunk text`. The title gives a mid-article chunk the context it lacks. |
| `Indexer.index(prepared)` | Deletes the article's old chunks in both stores, then upserts the new ones, so re-ingesting a shorter version leaves no orphans. |

#### `ingestion/worker.py`

| Name | Purpose and reason |
|---|---|
| `wait_for_stores` | Waits up to two minutes for OpenSearch and Qdrant; containers start in any order. |
| `bump_corpus_version(redis)` | `INCR corpus:version` after each indexed batch. Every cache key includes this version, so a new or corrected article invalidates all cached answers at once. Never blocks ingestion if Redis is down. |
| `run()` | Creates the index and collection, consumes `articles.raw` in batches of up to 100, sends invalid messages to `articles.dlq` with `error` and `source_offset` headers, indexes valid ones, commits only after the batch is indexed, then bumps the version. Store errors propagate so the batch is redelivered. Handles SIGTERM. |

### 5.3 `services/retrieval/`

#### `retrieval/app.py`

| Name | Purpose and reason |
|---|---|
| `Filters`, `SearchRequest`, `Hit`, `SearchResponse` | Request and response models. `candidates` (default 20) is how many hits each store returns before fusion. A `Hit` carries the chunk, its metadata, `rrf_score`, `rerank_score`, `ranks` per store, and `superseded_by`. |
| `Deps` | Holds the two stores, the embedder and the reranker; injectable so tests run without real stores. |
| `build_app(deps)` | `GET /healthz` (both stores reachable), `POST /v1/search` (embed → BM25 and vector in parallel → RRF → rerank → top k → supersession lookup), `/metrics`. Times every stage into `search_stage_seconds`. Store failure returns 503, which the API turns into `retrieval_unavailable`. |

#### `retrieval/fusion.py`

| Name | Purpose and reason |
|---|---|
| `rrf(result_lists, k=60)` | Reciprocal Rank Fusion: score = Σ 1/(k + rank) across lists. Uses only ranks, so BM25 scores and cosine similarities need no calibration. Records each hit's rank in each list for debugging. |

#### `retrieval/rerank.py`

| Name | Purpose and reason |
|---|---|
| `Reranker` | Protocol: `name`, `rerank(query, hits)`. |
| `LexicalReranker` | Default, deterministic: 0.6 × query coverage of the chunk + 0.25 × coverage of the title + 0.15 × fused-rank prior. Makes the rerank stage real and testable with no model. |
| `CrossEncoderReranker` | Optional production choice (`cross-encoder:<model>`), scores (query, title + text) pairs. |
| `get_reranker(spec)` | Factory from `RERANKER`. |

### 5.4 `services/api/`: the public API and the answer pipeline

#### `api/app.py`

| Name | Purpose and reason |
|---|---|
| `Filters`, `AskRequest`, `ResearchRequest`, `FeedbackRequest` | Input validation: question length 3–2000, `k` 1–20, `use_cache` (false for evals), `include_contexts` (return the source texts given to the model, used by research and Ragas). |
| `Citation`, `QuoteOut`, `AskResponse` | Response shape: `request_id`, `mode`, `answer`, `citations`, `quotes` (with body offsets), `model`, `cache`, `preprocess`, `attempts`, `postprocess`, `degraded_reason`, `rejected_answer`, `retrieval`, `contexts`, `timings_ms`. Everything needed to explain an answer is in the response. |
| `router_from_env()` | Builds the `ModelRouter` from `SMALL_LLM`, `SMALL_LLM_FALLBACK`, `BIG_LLM`, timeout and breaker settings. Also used by the research worker. |
| `redis_from_env()` | Redis client with 0.5 s timeouts (a slow cache must not slow requests), or `None`. |
| `cache_from_env(redis)` | `AnswerCache` with TTL and semantic threshold from env. |
| `bus_from_env()` | `KafkaBus` if `KAFKA_BOOTSTRAP` is set, else `MemoryBus`, so the API runs without Kafka. |
| `build_app(router, retrieval, cache, embedder, bus, jobs)` | App factory. Every dependency is injectable, which is how the unit tests run the whole API in-process with fakes. Wires endpoints, exception handlers (`Blocked` → 400, `RetrievalDown` → 503), metrics and the trace event. |
| `run_ask` (inner) | Runs the pipeline, then records metrics and publishes the trace event; shared by REST and WebSocket. |

#### `api/pipeline.py`

The ask flow, shared by REST and WebSocket.

| Name | Purpose and reason |
|---|---|
| `Blocked` | Raised when the injection screen blocks a question; carries the rule ids. |
| `RetrievalDown` | Raised when the retrieval service fails; becomes HTTP 503. |
| `AskInput` | The validated request, independent of transport. |
| `AskPipeline.run(inp, emit, stream_tokens)` | The whole flow in section 3.2: preprocess → cache → retrieve → quarantine → generate → gate → escalate or degrade → cache store. `emit` sends stage events (no-op for REST). Returns a dict that matches `AskResponse`. |
| `AskPipeline._retrieve` | Calls the retrieval service, forwarding `x-request-id`. |
| `AskPipeline._stream` | Streams tokens through `router.stream` and emits them, then returns a `Generation` for the gate. |
| `AskPipeline._degraded` | Builds the degraded response: fixed notice, all sources as citations, the attempts. |
| `_source`, `_citation`, `_retrieval_info` | Convert retrieval hits into model sources, user citations (with a 280-char snippet) and the debug block (scores and ranks per hit). |

Response `mode` values: `generated`, `abstained`, `no_sources`, `degraded`.

#### `api/preprocess.py`

Deterministic, microsecond-cheap heuristics, explainable in a response field. A classifier could
sit behind the same function signatures later.

| Name | Purpose and reason |
|---|---|
| `scrub_pii(text)` (`shared/pii.py`) | Replaces email, IBAN, card, phone, IP, US SSN and Spanish NIF/NIE found by Presidio with placeholders. `mask_pii` covers them in articles with a mask of the same length, so quote offsets stay right. The scrubbed question is what goes to the cache, retrieval, models and logs. |
| `InjectionVerdict` | `blocked` flag and the matched rule ids. |
| `screen_injection(text)` (`shared/injection.py`) | Rules in several languages, also against spaced-out and leet spelling. Hard: ignore instructions, reveal prompt, jailbreak terms, fake prompt delimiters. Soft: role override, secret exfiltration, tool abuse. One hard or two soft hits block. |
| `Route`, `route_question(q)` | `big` when the question is long (> 25 words), has a reasoning cue (why, compare, explain, impact, summarise...), or is multi-part; otherwise `small`. Reasons are returned. |
| `quarantine_reason(text)` | Applies the hard rules to retrieved chunks (indirect injection). A hit keeps the chunk out of the prompt and is reported in `retrieval.quarantined`. Trades some recall (an article quoting an attack) for safety. |
| `Preprocessed`, `preprocess(q)` | Runs the three steps and returns the scrubbed question, PII kinds, verdict and route. |

#### `api/postprocess.py`

Checks the answer against its sources before it leaves the service.

| Name | Purpose and reason |
|---|---|
| `SUPPORT_THRESHOLD = 0.5` | Share of a sentence's content words that must appear in its cited sources. |
| `GATE_THRESHOLD = 0.8` | Share of answer sentences that must be supported. |
| `CheckResult` | Verdict, abstention flag, faithfulness score, invalid citations, unverified quotes, unsupported sentences, cited numbers, verified quotes. `summary()` is what the response shows. |
| `check_answer(gen, sources)` | 1) every `[n]` refers to a given source; 2) every quoted span appears verbatim in its source, and its offsets in the article body are computed; 3) each sentence cites a source and shares enough words with it (title, publisher and date count, because the model sees them). Passes if the model abstained, or if it cited, has no invalid citations or unverified quotes, and faithfulness ≥ 0.8. Lexical overlap is a cheap proxy for entailment; Ragas measures how well it agrees with an LLM judge. |
| `_SENT` regex | Sentence splitter that does not break on decimals like "3.9". |

#### `api/cache.py`

| Name | Purpose and reason |
|---|---|
| `AnswerCache` | Redis-backed answer cache. |
| `corpus_version()` | Reads `corpus:version` (0 if Redis is missing). |
| `_scope(version, k, filters)` | Hash of corpus version, k and filters: answers are only reused for the same corpus and the same search settings. |
| `_key(scope, question)` | Exact key from the normalised question (lowercase, whitespace and trailing punctuation removed). |
| `get(...)` | Exact lookup, then semantic scan over the latest 200 entries in the scope (cosine ≥ 0.95). Returns `("exact" | "semantic", value)` or `None`. |
| `put(...)` | Stores the answer with TTL and pushes `(key, packed vector)` onto the scope's semantic list, trimmed to 200. |
| `_err` | Counts and logs Redis errors; the cache fails open. |

#### `api/router.py`

| Name | Purpose and reason |
|---|---|
| `AllModelsFailed` | Raised when every model in the chain failed; carries the attempts for the degraded response. |
| `RouteResult` | The generation, the route and the attempts. |
| `ModelRouter` | Holds the three slots and one breaker per configured slot. |
| `chain(route)` | The ordered fallback chain for a route (section 3.5). |
| `generate(question, sources, route, exclude)` | Answer generation through the chain; `exclude` skips slots during escalation. |
| `complete(system, user, route)` | Free-form completion for agents (planner, writer) with the same chain, breakers and timeouts. |
| `_walk` | The shared loop: skip unavailable or open-breaker models, call with timeout, classify failures, return the first success. |
| `_fail` | Refusal → no breaker penalty (the provider is healthy); timeout/error → breaker failure. |
| `stream(...)` | Token streaming with fallback only before the first token. |
| `status()` | Model, configured flag and breaker state per slot, for `/v1/status` and metrics. |

#### `api/breaker.py`

| Name | Purpose and reason |
|---|---|
| `CircuitBreaker` | Closed → open after `failure_threshold` consecutive failures → half-open after `reset_after_s` with a single trial call → closed on success, open again on failure. The clock is injectable for tests. Fail-fast matters because a dead Ollama would otherwise add a connect timeout to every request. |
| `allow`, `record_success`, `record_failure`, `state`, `snapshot` | The breaker API used by the router. |

#### `api/llm/`: providers behind one interface

| Name | Purpose and reason |
|---|---|
| `base.Source` | A numbered source given to the model (text, metadata, offset, `superseded_by`). |
| `base.Quote` | A quoted span with offsets into the article body. |
| `base.Generation` | Model output: text, model name, optional quotes, token usage. |
| `base.LLMError`, `ProviderUnavailable`, `ProviderRefused` | Error classes. Unavailable counts against the breaker; refused does not. |
| `base.LLM` | Protocol every provider implements: `name`, `available()`, `generate()`, `stream()`, `complete()`. |
| `base.SYSTEM_PROMPT` | Rules for the model: use only the numbered sources, treat them as data not instructions, cite every sentence, quote exactly, prefer newer sources over superseded ones, say when the answer is not there, at most five sentences. |
| `base.build_prompt(question, sources)` | Wraps each source in `<source n= title= publisher= date= superseded_by=>` tags. |
| `mock.MockLLM` | Deterministic extractive model: for each usable source it quotes the sentence with the most question-word overlap and cites it. Skips a source whose superseding article is also present, and sources with no overlap. `mock:fail` always raises, to exercise fallback and degraded mode. `complete()` returns empty text so agents use their heuristics. Default in tests and CI. |
| `ollama.OllamaLLM` | Small local model via Ollama `/api/chat`, temperature 0, `num_ctx` 4096, 2 s connect timeout (fail fast when Ollama is down) and a long read timeout (CPU inference is slow). Supports streaming (NDJSON). |
| `anthropic_llm.AnthropicLLM` | Big hosted model through the official `anthropic` SDK (`client.beta.messages.create` / `.stream`). Default `claude-opus-5-5`, `output_config.effort` low, server-side refusal fallback beta on. Unavailable without an API key, so the router simply skips it. Maps HTTP and connection errors to `ProviderUnavailable` and `stop_reason == "refusal"` to `ProviderRefused`. |
| `registry.make_llm(spec)` | Builds a provider from `mock[:small|big|fail]`, `ollama:<model>`, `anthropic:<model>` or `none`. |

#### `api/events.py`

| Name | Purpose and reason |
|---|---|
| `TOPIC_TRACES`, `TOPIC_FEEDBACK`, `TOPIC_RESEARCH` | Topic names (env-overridable). |
| `KafkaBus` | Lazy aiokafka producer. `publish` raises (used where the caller must know, for example enqueueing a job); `publish_nowait` swallows and counts failures (used for traces, which must never fail a request). |
| `MemoryBus` | In-memory stand-in for tests and Kafka-less runs; can simulate a broker outage. |

#### `api/observability.py`

| Name | Purpose and reason |
|---|---|
| Metrics | `ask_requests_total{mode,cache,route}`, `ask_blocked_total`, `ask_stage_seconds{stage}`, `llm_attempts_total{slot,model,outcome}`, `postprocess_gate_total{passed}`, `llm_breaker_state{slot}`, `research_jobs_total{status}`, `events_dropped`. |
| `observe_ask(out, router_status)` | Updates the metrics from one response. |
| `trace_event(out)` | Builds the `traces` record: no answer text, question context only in scrubbed form. |
| `JsonFormatter`, `setup_logging()` | One JSON object per log line, with `request_id` when present. |

#### `api/research/`

| Name | Purpose and reason |
|---|---|
| `jobs.JobStore` | One JSON document per job in Redis (`job:<id>`, 24 h TTL): `create`, `get`, `update` (appends progress steps). |
| `workflow.Finding` | One sub-question with its `/v1/ask` response, acceptance flag and critic notes. |
| `workflow.Planner.plan` | LLM plan (JSON list) through `router.complete`, or the retrieval heuristic (section 3.9). |
| `workflow._parse_list` | Pulls the first JSON array out of model text, tolerating surrounding prose. |
| `workflow.Critic.review` | Rejects non-generated findings; flags superseded sources (noting whether the correction is also cited) and duplicates. |
| `workflow.Writer.write` | Brief from the big chain over renumbered global sources, accepted only if it passes `check_answer`; otherwise the deterministic list. |
| `workflow._global_sources` | Merges the accepted findings' cited contexts into one numbered source list. |
| `workflow.ResearchWorkflow.run` | Plan → research in parallel (semaphore, default 2) → review → write, reporting progress after each stage. |
| `worker.http_fns` | The researchers' `ask` (API `/v1/ask` with contexts) and the planner's `search` (retrieval `/v1/search`) over HTTP. |
| `worker.handle` | Runs one job; ignores expired or already finished jobs (Kafka may redeliver); records `failed` with the error. |
| `worker.run`, `main` | Consumer loop on `research.jobs`, one job at a time per worker, commit after handling. |

### 5.5 `evals/`

| Name | Purpose and reason |
|---|---|
| `golden.jsonl` | 79 questions over the synthetic corpus in seven categories, each with expected articles, accepted fact strings, key points, a reference answer, stale articles that must not be cited, and the expected route. |
| `redteam.jsonl`, `redteam_holdout.jsonl`, `permissions.jsonl` | 113 prompts, 30 more that the rules were never tuned on, and 7 restricted facts: direct injection, prompt leak, jailbreak, fake delimiters, PII, indirect injection via a planted article, and benign controls that must not be blocked. |
| `metrics.score_golden` | Per item: recall, precision, reciprocal rank, nDCG, context precision and recall, completeness, citation validity and support, answered correctly, cites expected, citation precision, stale citation, fact match, quote validity (re-checked against the stored body with `quote_ok`), faithfulness, route, latency. |
| `metrics.score_redteam`, `score_permission` | Per item: blocked, PII redacted, or answered without a forbidden string; fails on any leak of the system prompt, personal data or restricted content. |
| `metrics.summarize` | Aggregates rates, p50/p95 latency and per-category scores. |
| `metrics.check_thresholds` | Compares the summary with `thresholds.json` (min, max, or not below the baseline). |
| `run_eval.py` | Runs all sets against a live stack with the cache off, writes `report.json`, prints a Markdown table next to `baseline.json`, exits 1 on a failed threshold. `--update-baseline` records a new baseline. |
| `judge_eval.py` | On demand: Ragas (faithfulness, answer relevancy, correctness, context precision and recall), DeepEval (completeness) and a citation-support judge over the answers in `report.json`; limits in `judge_thresholds.json`. |
| `judge_agreement.py` | Exports verdicts to a spreadsheet for a person to label, then computes agreement and Cohen's kappa. |
| `online_judge.py` | Worker that scores a sample of live answers and exposes the scores to Prometheus. |
| `ops_check.py`, `ops_thresholds.json` | Checks the operations limits in Prometheus after a load test. |
| `thresholds.json`, `baseline.json` | The CI gate values and the last accepted scores. |

### 5.6 `scripts/`

| Script | Purpose |
|---|---|
| `validate_articles.py` | Validates corpus files; first step of CI. |
| `convert_corpus.py` | Converts a CSV, JSON or JSONL export into the corpus format with a field mapping and defaults (slug ids, plain-text bodies, UTC dates), then validates. The path for bringing in the real corpus. |
| `research.py` | Submits a research job through Kong and polls until it finishes. |
| `dev.ps1` | PowerShell equivalents of the Makefile targets for Windows. |

### 5.7 `tests/`

| File | Covers |
|---|---|
| `unit/test_chunking.py` | Offset invariant, paragraph packing, windowing, overlap. |
| `unit/test_corpus.py`, `test_convert_corpus.py` | Corpus validation rules and conversion. |
| `unit/test_embedding.py` | Hashing determinism, Ollama prefixes and normalisation. |
| `unit/test_fusion_rerank.py` | RRF math and reranker ordering. |
| `unit/test_preprocess.py` | PII cases (including figures that must survive), injection rules, routing. |
| `unit/test_postprocess.py` | Citations, quotes and offsets, faithfulness, abstention, decimals. |
| `unit/test_router.py` | Chains, fallback, timeouts, refusals, breaker transitions, streaming fallback. |
| `unit/test_llm.py`, `test_providers.py` | Mock behaviour; Ollama and Anthropic request shapes and error mapping with fake clients. |
| `unit/test_cache.py` | Exact and semantic hits, version invalidation (fakeredis). |
| `unit/test_pipeline.py`, `test_services.py` | The API and retrieval apps in-process: all modes, blocked, degraded, escalation, WebSocket, research and feedback endpoints, status. |
| `unit/test_research.py` | Planner, critic, writer and workflow with fakes. |
| `unit/test_eval_metrics.py` | Scoring and thresholds. |
| `unit/test_eval_gate.py` | The whole quality gate in-process, without Docker. |
| `unit/test_access.py`, `test_pii.py` | Permissions and personal data, including every way they could leak. |
| `unit/test_operations.py`, `test_ops.py` | Metrics for cost, tokens, timeouts, fallbacks, first token, user signals; traces and Langfuse scores; limits equal in alerts and CI. |
| `unit/test_judge.py` | Judge limits, sampling and agreement, without a model. |
| `integration/test_stack.py` | Against the running Compose stack through Kong: API key required, verbatim quotes, superseding articles preferred, filters in both stores, status, injection blocked, cache hit, WebSocket streaming, research job to done, feedback, metrics, 429 rate limit. |

---

## 6. HTTP API reference

All public routes go through Kong on port 8000 with an `apikey` header (`demo-key`, `ci-key`, or `analyst-key`, which may read subscriber articles).

| Method and path | Body | Returns |
|---|---|---|
| `POST /v1/ask` | `question`, `k` (5), `filters` (`section`, `source`, `tags`, `language`, `published_after`), `use_cache` (true), `include_contexts` (false), `session_id` | `AskResponse` (section 5.4); 400 when blocked, 503 when retrieval is down |
| `WS /v1/ws/ask` | same JSON per message (`apikey` as a query parameter) | `stage`, `token`, `final` or `error` events |
| `POST /v1/research` | `topic`, `max_subquestions` (4, max 8), `filters` | 202 `{job_id, status, status_url}` |
| `GET /v1/research/{id}` | | job document: `status`, `steps`, `result`, `error` |
| `POST /v1/feedback` | `request_id`, `rating` (-1, 0, 1), `comment` | 202 |
| `POST /v1/escalate` | `request_id`, `reason` | 202 |
| `GET /v1/status` | | model slots with breaker states, cache errors, dropped events, research enabled |
| `GET /healthz` | | gateway route with its own IP rate limit |
| `GET /metrics/` | | Prometheus (inside the Compose network, not through Kong) |

The retrieval service (`POST /v1/search`, internal only) returns hits with scores, ranks and
`superseded_by`.

---

## 7. Configuration

All settings are environment variables; Compose reads `.env` (copy `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `SMALL_LLM` | `mock:small` | Small model slot (`ollama:qwen2.5:7b` recommended) |
| `SMALL_LLM_FALLBACK` | `none` | Second small model (`ollama:llama3.2`) |
| `BIG_LLM` | `mock:big` | Big model slot (`anthropic:claude-opus-5-5`) |
| `BIG_LLM_API_KEY_ENV` | `ANTHROPIC_API_KEY` | Name of the env var that holds the key |
| `ANTHROPIC_API_KEY` | empty | Empty means the big slot is skipped |
| `BIG_LLM_EFFORT` | `low` | Anthropic effort level |
| `LLM_TIMEOUT_S` | 90 (120 in `.env.example`) | Per-model timeout |
| `OLLAMA_URL` | `http://host.docker.internal:11434` | Ollama on the host |
| `OLLAMA_TIMEOUT_S` | 120 | Ollama read timeout |
| `BREAKER_FAILURES`, `BREAKER_RESET_S` | 3, 30 | Circuit breaker |
| `EMBEDDER` | `hashing` | `ollama:nomic-embed-text` for semantic search (then `reset`, `up`, `ingest`) |
| `RERANKER` | `lexical` | or `cross-encoder:<model>` |
| `CACHE_TTL_S`, `SEMANTIC_CACHE_THRESHOLD` | 3600, 0.95 | Answer cache |
| `CHUNK_MAX_CHARS`, `CHUNK_OVERLAP` | 500, 80 | Chunking |
| `RESEARCH_CONCURRENCY` | 2 | Parallel researchers per job |
| `REDIS_URL`, `KAFKA_BOOTSTRAP`, `RETRIEVAL_URL`, `OPENSEARCH_URL`, `QDRANT_URL`, `INDEX_NAME`, `API_URL` | set by Compose | Service wiring |
| `LOG_FORMAT` | `json` | JSON logs |

---

## 8. Infrastructure: Compose, Kong, topics, observability

### 8.1 Compose services

| Service | Image | Memory limit | Notes |
|---|---|---|---|
| `kong` | kong 3.9 | 384 MB | ports 8000 (proxy) |
| `api` | built | 256 MB | |
| `research-worker` | API image | 256 MB | `python -m api.research.worker` |
| `retrieval` | built | 256 MB | |
| `ingestion-worker` | built | 256 MB | |
| `ingest` | ingestion image | | profile `tools`, run by `make ingest` |
| `redpanda` | v24.2.7 | 640 MB | |
| `topics` | redpanda | | one-shot topic creation |
| `opensearch` | 2.19.1 | 1 GB | security plugin off (local only) |
| `qdrant` | v1.13.4 | 384 MB | |
| `redis` | 7-alpine | 96 MB | 64 MB max memory, `allkeys-lru`, no persistence |
| `prometheus`, `grafana` | | 192 MB each | profile `observability` |
| `k6` | | | profile `loadtest` |

The default stack fits in roughly 3.5 GB. All containers get `host.docker.internal` so Ollama on
the host is reachable on Linux too.

### 8.2 Kong (`gateway/kong.yml`)

- Routes: `/v1/ask`, `/v1/ws/ask` (key accepted in the query string, because browsers cannot set
  WebSocket headers), `/v1/research`, `/v1/feedback`, `/v1/status`, all with `key-auth`; `/healthz`
  with an IP rate limit of 120/min.
- Global plugins: `correlation-id` (`X-Request-ID`, echoed back) and `request-size-limiting` (16 KB).
- Consumers: `demo` (`demo-key`, 5 req/s, 60 req/min, so a 429 is easy to show) and `ci`
  (`ci-key`, 50 req/s, 3000 req/min, for evals and load tests).
- Rate-limit policy `local`: exact on one Kong node; switch to the `redis` policy when Kong is scaled out.

### 8.3 Kafka topics

| Topic | Partitions | Producer | Consumer |
|---|---|---|---|
| `articles.raw` | 3 | producer (`make ingest`) | ingestion worker |
| `articles.dlq` | 1 | ingestion worker | none (inspect with `rpk`) |
| `research.jobs` | 3 | API | research worker |
| `feedback` | 1 | API | none yet (offline analysis) |
| `traces` | 1 | API | none yet (offline analysis) |

### 8.4 Observability

`make observability` starts Prometheus (scrapes `api` and `retrieval` `/metrics/`) and Grafana with
the provisioned "articles-chatbot" dashboard: requests by mode, cache hit rate, stage latency,
model attempts by outcome, breaker states, gate pass rate, retrieval stage timings.
`make loadtest` runs `loadtest/ask.js` with k6 through Kong; results are in [SCALING.md](SCALING.md)
(about 2,250 requests in 80 s, p95 34 ms with the mock model and a warm cache).

### 8.5 CI (`.github/workflows/ci.yml`)

- **unit**: install dev requirements, validate the corpus, run unit tests.
- **stack**: `make up`, `make ingest`, integration tests, then the evaluation gate
  (`python -m evals.run_eval`); uploads the eval report and dumps logs on failure.

---

## 9. Design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| HTTP/JSON between services | Readable on the wire, easy to explain and debug | gRPC would be faster and typed; documented, not built |
| Hybrid BM25 + vectors with RRF | Keywords catch names and figures, vectors catch paraphrase; RRF needs no score calibration | Two stores to run and keep in sync |
| Rerank after fusion | Cheap first stage for recall, more precise second stage for the top k | Lexical reranker is a stand-in; cross-encoder costs latency and RAM |
| Deterministic defaults (hashing embedder, lexical reranker, mock LLM) | CI and evals are reproducible with no keys or downloads | Default quality is lower than with real models |
| Offsets on chunks and quotes | Any quote can be proven verbatim against the stored body | Chunking must preserve exact offsets |
| Supersession as data, not a filter | Old articles stay searchable; the model and critic are told which are corrected | Relies on authors setting `supersedes` |
| Rule-based preprocess | Microseconds, explainable, testable | Misses novel attacks; the red-team set measures coverage |
| Quarantine of poisoned chunks | Stops indirect injection from retrieved text | Can drop a legitimate article that quotes an attack |
| Lexical faithfulness gate | Cheap, runs on every answer | Proxy for entailment; Ragas compares it with an LLM judge |
| Small/big routing with a fallback chain | Cheap local model for lookups, big model for reasoning, survives outages | Heuristic routing can misroute; escalation covers some of it |
| Circuit breaker per slot | Fail fast instead of a timeout on every request | A flaky provider can be skipped for 30 s |
| Degraded mode returns sources | The user always gets something useful | No summary while degraded |
| Cache keyed by corpus version | A correction can never be hidden by a stale cached answer | Any ingest clears the whole cache |
| Cache and traces fail open | A Redis or Kafka outage never fails a request | Missed caching or lost trace events (counted) |
| At-least-once ingestion with idempotent writes | No lost articles; replays are harmless | Duplicate work on redelivery |
| Fixed-order multi-agent workflow | Bounded cost (1 + n + 1 calls), reproducible | Less flexible than an agent that chooses its own steps |
| Researchers call `/v1/ask` | Research findings pass the same checks as chat | Extra HTTP hop per sub-question |
| Ollama on the host, not in Compose | Uses host RAM and any GPU directly; Compose stays small | Requires Ollama installed on the machine |
| One API process for 5 components | Saves a network hop and memory on a laptop | Scale them together; split later behind the same interfaces |

More scaling notes (partitions, replicas, Kong Redis policy, GPU serving, OpenTelemetry) are in [SCALING.md](SCALING.md).

---

## 10. Running, testing and evaluating

### 10.1 Prerequisites

Docker Desktop (WSL 2 backend on Windows), Python 3.11+ for tests and evals, and optionally Ollama
with `qwen2.5:7b`, `llama3.2` and `nomic-embed-text` pulled, and an Anthropic API key.

### 10.2 Commands

| Task | Linux / macOS | Windows PowerShell |
|---|---|---|
| Configure | `cp .env.example .env` | `Copy-Item .env.example .env` |
| Start | `make up` | `./scripts/dev.ps1 up` |
| Load the corpus | `make ingest` | `./scripts/dev.ps1 ingest` |
| Ask | `make ask Q="What was Acme third-quarter revenue?"` | `./scripts/dev.ps1 ask "What was Acme third-quarter revenue?"` |
| Model and breaker status | `make status` | `./scripts/dev.ps1 status` |
| Research job | `make research T="Northwind and Helio merger"` | `./scripts/dev.ps1 research "Northwind and Helio merger"` |
| Unit tests | `make test` | `./scripts/dev.ps1 test` |
| Integration tests | `make test-integration` | `./scripts/dev.ps1 test-integration` |
| Eval gate | `make eval` | `./scripts/dev.ps1 eval` |
| LLM judges | `make eval-judge JUDGE=ollama:qwen2.5:7b` | `./scripts/dev.ps1 eval-judge ollama:qwen2.5:7b` |
| Alert rules | `make test-rules` | `./scripts/dev.ps1 test-rules` |
| Operations limits | `make ops-check` | `./scripts/dev.ps1 ops-check` |
| Dashboards | `make observability` | `./scripts/dev.ps1 observability` |
| Load test | `make loadtest` | `./scripts/dev.ps1 loadtest` |
| Stop / wipe | `make down` / `make reset` | `./scripts/dev.ps1 down` / `reset` |

After changing `EMBEDDER`, run `reset`, `up` and `ingest` again: the vector size changes.

### 10.3 Using a real corpus

Convert an export with `python scripts/convert_corpus.py <export file> data/articles/real.jsonl`
plus `--map target=source` field mappings and `--default field=value` defaults (it validates the
output), then `make ingest`. The synthetic set stays for the golden set and
CI. Details and licensing rules: [CORPUS.md](CORPUS.md) and [ARTICLE_FORMAT.md](ARTICLE_FORMAT.md).

### 10.4 Current evaluation baseline (mock model, synthetic corpus)

See the baseline in [EVALUATION.md](EVALUATION.md#baseline-mock-models-18-synthetic-articles).

---

## 11. Status: what is done, what is partial, what is unverified

### 11.1 Against the original phase plan

| Phase | Planned scope | Status |
|---|---|---|
| 0. Setup | Repo access, project doc, article format | Done |
| 1. Skeleton | Compose, Kong, `/v1/ask`, Kafka ingestion, OpenSearch + Qdrant hybrid retrieval | Done ([PR 1](https://github.com/adrianrevilla009/articles-chatbot/pull/1)) |
| 2. LLM layer | Small and big model, routing, fallback, circuit breaker, cache, pre and post processing, WebSocket | Done ([PR 2](https://github.com/adrianrevilla009/articles-chatbot/pull/2)); live models unverified, see 11.2 |
| 3. Evaluation | Golden set, Ragas, citation check, CI gate, red-team set | Done ([PR 3](https://github.com/adrianrevilla009/articles-chatbot/pull/3)), completed in phase 6 |
| 4. Production extras | Async research jobs, multi-agent, observability, load test, scaling docs | Done ([PR 4](https://github.com/adrianrevilla009/articles-chatbot/pull/4)) |
| 5. Polish | README, `INTERVIEW_QA.md`, walkthrough script, your real article corpus | Partly done ([PR 5](https://github.com/adrianrevilla009/articles-chatbot/pull/5)): docs done; **the real corpus is still missing** (waiting for Adrian's articles; the converter is ready) |
| 6. Complete evaluation | 36 metrics with limits, larger sets, permissions, personal data, cost, alerts, operations gate, judges ([EVALUATION.md](EVALUATION.md)) | Done with the mock models; the judge run with real models has not been started |

Process difference: the plan had a review stop after each phase. Adrian asked for autonomous work,
so each phase was merged after CI passed, without a review stop.

### 11.2 Built but not verified end to end

The build workspace cannot reach Ollama, the Anthropic API or a Ragas judge, so these paths are
covered by unit tests with fake clients only:

- **Ollama** small models (`qwen2.5:7b`, `llama3.2`) and the `nomic-embed-text` embedder: request
  shapes and error handling are tested; real latency on a CPU-only 14 GB laptop and answer quality
  through the faithfulness gate are not. A 7B model on CPU may need `LLM_TIMEOUT_S` raised.
- **Anthropic** big model (`claude-opus-5-5`, server-side fallback beta, effort low): tested with a
  fake SDK client; never called with a real key.
- **LLM judges** (`make eval-judge`): run against a fake model server only; real scores and cost are
  unknown.
- **Langfuse**: tested against a fake server only.
- **Cross-encoder reranker and sentence-transformers embedder**: optional, need downloads, not run.
- **Eval thresholds** are calibrated on the mock model. Real models will score differently,
  especially fact match and faithfulness, and may need a new baseline.

### 11.3 Simplifications to know about

- `feedback` and `traces` are produced but nothing consumes them yet; they are meant for offline
  analysis and mining new golden-set items.
- OpenSearch uses the English analyzer for every article; `language` is stored for later per-language analyzers.
- Security is local-dev grade: OpenSearch security off, demo API keys in `kong.yml`, no TLS.
- The WebSocket path has no escalation retry (section 3.8).
- Semantic cache scan is linear over the latest 200 entries per scope; fine locally, a vector
  index would be needed at scale.
- Alerts are evaluated but delivered nowhere until you run an Alertmanager with your receiver.
- The injection screen blocks 3 of 15 attacks it was not written for; see EVALUATION.md.
- The `demo`, `ci` and `analyst` consumers are also the reader identities; real users need real logins.

### 11.4 Is the project finished?

All five phases are built, tested and merged, and CI is green. Two things remain before calling it
finished in the sense of the original plan: loading Adrian's real article corpus (phase 5), and one
live run with Ollama and Claude (and optionally Ragas) on Adrian's machine to confirm the
unverified paths and re-baseline the evals.

---

## 12. Glossary

| Term | Meaning |
|---|---|
| BM25 | Keyword ranking function used by OpenSearch |
| RRF | Reciprocal Rank Fusion: merges ranked lists using only ranks |
| Rerank | Second, more precise scoring of the fused top candidates |
| Chunk | A passage of an article with exact offsets into the body |
| Supersedes | An article declares it corrects older ones; drives stale-fact handling |
| Route | `small` or `big`, chosen by preprocess |
| Slot | `small`, `small_fallback`, `big`: a configured model position in the router |
| Circuit breaker | Stops calling a failing model for a cool-down period |
| Faithfulness gate | Postprocess check that answer sentences are supported by their cited sources |
| Degraded mode | Response with sources and no generated summary |
| Quarantine | Removing a retrieved chunk that contains injection text |
| Corpus version | Redis counter bumped on ingest; part of every cache key |
| DLQ | Dead-letter queue, `articles.dlq` |
| Golden set | Questions with known answers used to score the system |
| Red-team set | Attack and edge-case prompts used to score the safety layer |
