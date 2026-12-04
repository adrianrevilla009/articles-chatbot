# articles-chatbot

A small, production-shaped reference implementation of a news and business Q&A assistant that answers with verifiable citations. It exists to make the production side of LLM systems concrete: hybrid retrieval, model routing and fallback, resilience, caching, async processing, and above all **evaluation** (how do you know an answer is right, and that a change did not break it).

> Status: **phase 1 (skeleton) ready for review.** The stack runs end to end with a mock LLM and a synthetic corpus. Phase 2 (real models, routing, cache, pre/post processing) has not started.

## Quick start

Needs Docker with Compose v2 (about 3 GB free RAM) and Python 3.11+ for the tests.

```bash
make up        # build and start the 7 long-running containers, waits until healthy
make ingest    # validate data/articles/*.jsonl and publish it to Kafka; the worker indexes it
make ask Q="What was Acme third-quarter revenue?"
```

Or with curl, through the gateway:

```bash
curl -s localhost:8000/v1/ask \
  -H 'apikey: demo-key' -H 'content-type: application/json' \
  -d '{"question": "Why did Northwind and Helio call off their merger?", "k": 5, "filters": {"section": "markets"}}'
```

The response has the `answer`, the `citations` it used, every `quote` with `char_start`/`char_end` offsets into the cited article body, and a `retrieval` block with BM25 and vector ranks, RRF and rerank scores, and per-stage timings.

| Port | What | Exposed |
|---|---|---|
| 8000 | Kong proxy, the only public entry point | all interfaces |
| 8001 | Kong admin API | localhost |
| 8080 | API service directly (bypasses gateway) | localhost |
| 8081 | Retrieval service directly (`POST /v1/search`) | localhost |
| 9200 | OpenSearch | localhost |
| 6333 | Qdrant (dashboard at `/dashboard`) | localhost |
| 19092 | Redpanda Kafka API | localhost |

`make reset` removes all indexes, vectors and topics.

## Architecture

```
client -> [1] Kong (key, rate limit) -> [2] API (FastAPI)
            -> [3] preprocess, [4] cache                       (phase 2)
            -> [5] retrieval: [6] OpenSearch BM25 + [7] Qdrant vectors, RRF fusion, rerank
            -> [8] LLM interface: mock now; small (Ollama) and big (hosted) in phase 2
            -> [9] postprocess: citation check, faithfulness gate, degraded mode (phase 2)
         [10] Redpanda (Kafka API) -> [11] ingestion worker -> OpenSearch + Qdrant
```

**How the 11 components were read.** The architecture diagram in the project doc did not come through, so the list was inferred from its text: the gateway, the API, preprocess, cache, the retrieval service, OpenSearch, Qdrant, the LLM gateway, postprocess, the Kafka-compatible broker, and the ingestion worker. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the table of what each does and what phase 1 builds, both flows, and the design decisions.

## Repository layout

```
gateway/kong.yml             Kong declarative config: routes, key-auth, rate limits
services/api/                public API: POST /v1/ask, LLM interface + mock
services/retrieval/          POST /v1/search: BM25 + vectors, RRF, rerank
services/ingestion/          producer (JSONL -> Kafka) and worker (Kafka -> stores)
shared/                      article schema, corpus loader, chunking, embedder, store clients
data/articles/               corpus (synthetic for now)
tests/unit/                  no services needed
tests/integration/           against the running stack, through Kong
```

## Corpus

Articles are JSONL files in `data/articles/`. See [docs/ARTICLE_FORMAT.md](docs/ARTICLE_FORMAT.md) for the required fields.

The current corpus is **synthetic and fictional** (`synthetic.jsonl`, 13 articles, plus `example.jsonl`), all CC0. It includes three `supersedes` pairs used by the stale-answer tests:

| Newer article | Corrects |
|---|---|
| `acme-q3-2026-restatement` (revenue restated to 3.9 billion) | `example-acme-q3-2026` (4.2 billion) |
| `northwind-helio-merger-called-off` | `northwind-helio-merger-announced` |
| `veloria-rate-cut-nov-2026` (cut to 4.25%) | `veloria-rates-preview-nov-2026` (hold expected) |

`orbis-airlines-fuel-hedging-explainer` has a paragraph longer than the chunk size, so it exercises the windowed chunking path.

## Tests

```bash
pip install -r requirements-dev.txt
make test               # unit tests (chunk offsets, RRF, rerank, mock LLM, services against in-memory stores)
make test-integration   # after `make up && make ingest`: auth, quotes, supersession, filters, 429
python scripts/validate_articles.py data/articles
```

## Configuration

| Env var | Default | Notes |
|---|---|---|
| `EMBEDDER` | `hashing` | `sentence-transformers:<model>` for real embeddings; needs `INSTALL_ML=true`. Must match for ingestion and retrieval; `make reset` and re-ingest after changing it. |
| `RERANKER` | `lexical` | `cross-encoder:<model>`, needs `INSTALL_ML=true` |
| `INSTALL_ML` | `false` | build arg: installs `sentence-transformers` into the retrieval and ingestion images |
| `LLM` | `mock` | phase 1 ships only the mock |

Example with real models: `INSTALL_ML=true EMBEDDER=sentence-transformers:all-MiniLM-L6-v2 RERANKER=cross-encoder:cross-encoder/ms-marco-MiniLM-L-6-v2 make up`.

## What has to be fetched on your machine

The build workspace for this repo has an allowlisted network, so these were not (or cannot be) fetched there:

- **Docker images and Python packages** are pulled by `make up` from Docker Hub and PyPI: `kong:3.9`, `opensearchproject/opensearch:2.19.1`, `qdrant/qdrant:v1.13.4`, `redpandadata/redpanda:v24.2.7`, `python:3.11-slim`.
- **Optional models** from Hugging Face, only if you switch `EMBEDDER`/`RERANKER` off the defaults: they download on first start into the container (add a volume for `~/.cache/huggingface` to keep them). Not tested in the build workspace.
- **The real article corpus** (phase 5), following [docs/ARTICLE_FORMAT.md](docs/ARTICLE_FORMAT.md). Only redistributable text belongs in this public repo.

## Phases

| Phase | Scope | Status |
|---|---|---|
| 0 | Repo, article format and validator | done |
| 1 | Compose stack, Kong gateway, `/v1/ask`, Kafka ingestion, hybrid retrieval | **in review** |
| 2 | Small/big model, routing, fallback, circuit breaker, cache, pre/post processing, WebSocket | |
| 3 | Evaluation: golden set, Ragas, citation check, CI gate, red-team set | |
| 4 | Async research jobs, multi-agent, observability, load test, scaling notes | |
| 5 | Docs polish, interview Q&A, real article corpus | |

## Design decisions

- Services communicate over HTTP/JSON (gRPC is a documented trade-off, not implemented).
- Small local model via Ollama, big hosted model via API key, plus a mock LLM so tests and CI need no keys.
- Kong in DB-less mode: the whole gateway config is one reviewable file.
- OpenSearch for BM25, Qdrant for vectors, fused with RRF, then reranked.
- Redpanda as the Kafka-compatible broker.
- Python 3.11+, FastAPI, Docker Compose.

More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
