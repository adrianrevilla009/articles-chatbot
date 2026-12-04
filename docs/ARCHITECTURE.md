# Architecture

## The 11 components (our reading)

The project doc's architecture diagram ("request flow and stores, 11 components") did not come
through, so the list below is inferred from the doc's text: the phase scopes, the decisions, and
the sentence *"A cache hit returns at the cache. On a miss the request retrieves, generates through
the small or big model, and is checked before it leaves. If the model provider is down, the answer
degrades to the retrieved sources without a generated summary."* Correct it if the diagram says otherwise.

| # | Component | Role | Phase 1 |
|---|---|---|---|
| 1 | **Gateway** (Kong, DB-less) | API keys, rate limits, request ids, payload size limit | **built** |
| 2 | **API** (FastAPI) | Public `/v1/ask`; orchestrates the request flow | **built** (retrieve, generate) |
| 3 | **Preprocess** | PII scrub, prompt-injection screen, difficulty router (small vs big) | phase 2 |
| 4 | **Cache** (Redis) | Exact and semantic answer cache; a hit returns here | phase 2 |
| 5 | **Retrieval service** | Embeds the query, searches both stores, RRF fusion, rerank, supersession lookup | **built** |
| 6 | **OpenSearch** | BM25 over chunks, metadata filters | **built** |
| 7 | **Qdrant** | Vector search over chunk embeddings, same filters | **built** |
| 8 | **LLM gateway** | One interface over the small (Ollama) and big (hosted) models plus a mock; routing, fallback, circuit breaker | interface + mock only |
| 9 | **Postprocess** | Citation check against `char_start`/`char_end`, faithfulness gate, degraded mode | phase 2 |
| 10 | **Broker** (Redpanda, Kafka API) | `articles.raw`, `articles.dlq`; later async jobs, feedback, traces | **built** (ingestion topics) |
| 11 | **Ingestion worker** | Consumes articles, validates, chunks, embeds, indexes both stores | **built** |

## Request flow

```
client
  │  POST /v1/ask  (apikey header)
  ▼
[1] Kong ── key-auth, rate-limiting, correlation-id, request-size-limiting
  │
  ▼
[2] API ──(3 preprocess, 4 cache: phase 2)──┐
  │                                         │
  │ POST /v1/search  (HTTP/JSON)            │
  ▼                                         │
[5] Retrieval                               │
  ├── BM25 ──────────► [6] OpenSearch       │
  ├── vector ────────► [7] Qdrant           │
  ├── RRF fusion (k=60)                     │
  ├── rerank                                │
  └── superseded_by lookup (OpenSearch)     │
  │                                         │
  ▼                                         │
[8] LLM interface ── mock in phase 1 ◄──────┘
  │
  ▼
(9 postprocess: phase 2) ──► answer + citations + verbatim quotes with offsets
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
  └── commit offsets after the batch is indexed (at-least-once, idempotent writes)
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

## Known limits of phase 1

- English analyzer for every document; `language` is stored but not yet used to pick an analyzer.
- The worker indexes one article at a time with `refresh=wait_for`, roughly one article per second.
  Correct, but slow for a large corpus; batching across articles is a phase 4 item.
- No auth between internal services; only the gateway is exposed beyond localhost.
- Dev-only settings: OpenSearch security plugin disabled, API keys in `gateway/kong.yml`.
