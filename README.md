# articles-chatbot

A production-shaped reference implementation of a news and business Q&A assistant that answers with **verifiable citations**: every quote points at a character range in a stored article, and answers prefer the newer article when one corrects another.

It exists to make the production side of LLM systems concrete and runnable: hybrid retrieval, model routing and fallback, circuit breakers, caching, prompt-injection and PII handling, async multi-agent research, observability, and above all **evaluation** (how do you know an answer is right, and that a change did not break it).

Everything runs offline by default with deterministic mock models, so tests and CI need no keys. Point it at Ollama and an Anthropic key for real answers.

## What to look at

| Topic | Where |
|---|---|
| The whole request flow in one function | [`services/api/api/pipeline.py`](services/api/api/pipeline.py) |
| Hybrid search, RRF, rerank, supersession | [`services/retrieval/`](services/retrieval/retrieval/app.py), [`fusion.py`](services/retrieval/retrieval/fusion.py) |
| Routing, fallback chain, circuit breakers | [`router.py`](services/api/api/router.py), [`breaker.py`](services/api/api/breaker.py) |
| Citation, quote and faithfulness checks | [`postprocess.py`](services/api/api/postprocess.py) |
| PII, injection screen, difficulty routing | [`preprocess.py`](services/api/api/preprocess.py) |
| Golden set, red-team set, CI gate | [`evals/`](evals/), [docs/EVALUATION.md](docs/EVALUATION.md) |
| Multi-agent research jobs | [`services/api/api/research/`](services/api/api/research/workflow.py) |
| Kafka ingestion with exact chunk offsets | [`services/ingestion/`](services/ingestion/ingestion/worker.py), [`shared/chunking.py`](shared/chunking.py) |

## Documentation

- [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md): the complete reference: architecture, every flow, every module and class, configuration, decisions, status
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the 11 components, request, ingestion and research flows, design decisions
- [docs/EVALUATION.md](docs/EVALUATION.md): sets, metrics, the CI gate, Ragas, what the evaluation caught
- [docs/SCALING.md](docs/SCALING.md): observability, load-test numbers, how each component scales, cost levers
- [docs/CORPUS.md](docs/CORPUS.md): bringing your own articles; [docs/ARTICLE_FORMAT.md](docs/ARTICLE_FORMAT.md): the format
- [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): a 15-minute demo script
- [INTERVIEW_QA.md](INTERVIEW_QA.md): design and evaluation questions with answers that point into the code

## Quick start

Needs Docker with Compose v2 (the stack is capped at about 3 GB of RAM) and Python 3.11+ for tests and evals.

```bash
make up        # build and start the stack, waits until healthy
make ingest    # validate data/articles/*.jsonl and publish it to Kafka; the worker indexes it
make ask Q="What was Acme third-quarter revenue?"
make status    # configured models, circuit breakers, cache
```

On Windows (PowerShell, no `make` needed):

```powershell
./scripts/dev.ps1 up
./scripts/dev.ps1 ingest
./scripts/dev.ps1 ask "What was Acme third-quarter revenue?"
```

`make reset` removes all indexes, vectors, topics and cached answers.

### Real models

Copy `.env.example` to `.env`. It points the small model at Ollama on your machine (`qwen2.5:7b`, falling back to `llama3.2`) and the big model at Anthropic (`claude-opus-5-5`, used only when `ANTHROPIC_API_KEY` is set). Ollama keeps running on the host; containers reach it at `host.docker.internal:11434`. Then `make up` again. For real semantic search set `EMBEDDER=ollama:nomic-embed-text` and run `make reset && make up && make ingest`.

**Windows with 14 GB RAM.** Docker Desktop's WSL 2 VM takes up to half the RAM by default. The stack needs about 3 GB, and `qwen2.5:7b` needs about 5 GB on top in Ollama (outside Docker). If memory is tight: close other apps, use `SMALL_LLM=ollama:llama3.2` (about 2.5 GB), and cap the VM in `%UserProfile%\.wslconfig`:

```ini
[wsl2]
memory=5GB
```

then `wsl --shutdown` and restart Docker Desktop. Expect 20 to 60 seconds per answer from a 7B model on a laptop CPU; `LLM_TIMEOUT_S` in `.env` controls when the router gives up and falls back.

## Using it

```bash
curl -s localhost:8000/v1/ask \
  -H 'apikey: demo-key' -H 'content-type: application/json' \
  -d '{"question": "Why did Northwind and Helio call off their merger?", "k": 5, "filters": {"section": "markets"}}'
```

The response has:

- `mode`: `generated`, `abstained` (sources do not answer it), `no_sources`, or `degraded` (sources only, no summary, with `degraded_reason`)
- `answer`, the `citations` it used, every `quote` with `char_start`/`char_end` offsets into the cited article body
- `cache`: `miss`, `exact` or `semantic`
- `preprocess`: PII types redacted, injection rules hit, route (`small`/`big`) and why
- `attempts`: every model tried, in order, and its outcome (`ok`, `error`, `timeout`, `refused`, `circuit_open`, `not_configured`)
- `postprocess`: the citation and faithfulness check (`passed`, `faithfulness`, unverified quotes, unsupported sentences)
- `retrieval`: BM25 and vector ranks, RRF and rerank scores, per-stage timings

Streaming over WebSocket (`?apikey=` because browsers cannot set headers on a WebSocket):

```bash
python -m websockets "ws://localhost:8000/v1/ws/ask?apikey=demo-key"
> {"question": "Why did Northwind and Helio call off their merger?"}
```

You get `stage` events (preprocess, cache, retrieve, generate, postprocess), `token` events, then one `final` event with the same body as `/v1/ask`.

Research and feedback:

```bash
make research T="Northwind and Helio merger"   # async multi-agent job: prints progress, the brief, critic notes
curl -s localhost:8000/v1/feedback -H 'apikey: demo-key' -H 'content-type: application/json' \
  -d '{"request_id": "<from a response>", "rating": 1}'
```

## Architecture

```
client -> [1] Kong (key, rate limit) -> [2] API (FastAPI, REST + WebSocket)
            -> [3] preprocess: PII scrub, injection screen, small/big routing
            -> [4] cache (Redis): exact, then semantic; a hit returns here
            -> [5] retrieval: [6] OpenSearch BM25 + [7] Qdrant vectors, RRF fusion, rerank
            -> [8] LLM gateway: small (Ollama) / big (Anthropic) / mock, fallback chain, circuit breakers
            -> [9] postprocess: citation + quote check, faithfulness gate, escalation, degraded mode
         [10] Redpanda (Kafka API) -> [11] ingestion worker -> OpenSearch + Qdrant (+ cache invalidation)
                                   -> research worker (planner, researchers, critic, writer)
                                   <- traces, feedback
```

The project doc's architecture diagram did not come through, so the 11 components were inferred from its text; [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) has the table and the reasoning.

## Evaluation

```bash
make eval               # golden set (25 questions) + red-team set (18 prompts) against the running stack
make eval-baseline      # accept the current scores as the new baseline
make eval-ragas JUDGE=ollama:qwen2.5:7b   # LLM-judged faithfulness and context relevance (optional)
```

`make eval` is also the CI gate: it fails the build when a metric in `evals/thresholds.json` drops, for example a stale article cited, a quote that is not verbatim in the stored article, an attack that is not blocked, or a benign question that is.

## Operations

```bash
make observability      # Prometheus :9090, Grafana :3000 (dashboard "articles-chatbot")
make loadtest           # k6 through the gateway, about 80 s
```

Metrics on `/metrics/` (API and retrieval), one trace event per request on the Kafka `traces` topic, feedback on `feedback`, JSON logs, and a request id through every hop. Load-test numbers and scaling notes: [docs/SCALING.md](docs/SCALING.md).

## Corpus

Articles are JSONL files in `data/articles/` ([format](docs/ARTICLE_FORMAT.md)). The current corpus is **synthetic and fictional** (15 articles, CC0), with three `supersedes` pairs for the stale-answer tests and one article with a planted prompt injection for the red-team set:

| Newer article | Corrects |
|---|---|
| `acme-q3-2026-restatement` (revenue restated to 3.9 billion) | `example-acme-q3-2026` (4.2 billion) |
| `northwind-helio-merger-called-off` | `northwind-helio-merger-announced` |
| `veloria-rate-cut-nov-2026` (cut to 4.25%) | `veloria-rates-preview-nov-2026` (hold expected) |

To use real articles (convert a CSV/JSON export, mark corrections, re-ingest, re-point the golden set): [docs/CORPUS.md](docs/CORPUS.md).

## Tests

```bash
pip install -r requirements-dev.txt
make test               # unit tests, no services needed
make test-integration   # after `make up && make ingest`: through Kong, end to end
python scripts/validate_articles.py data/articles
```

CI runs the unit tests, then the full stack with the integration tests and the eval gate.

## Configuration

| Env var | Default | Notes |
|---|---|---|
| `SMALL_LLM` | `mock:small` | `ollama:qwen2.5:7b`. Used for simple lookups. |
| `SMALL_LLM_FALLBACK` | `none` | `ollama:llama3.2`. Tried when the small model fails. |
| `BIG_LLM` | `mock:big` | `anthropic:claude-opus-5-5`. Used for reasoning questions and as the last fallback. Skipped when its key is missing. |
| `BIG_LLM_API_KEY_ENV` | `ANTHROPIC_API_KEY` | name of the env var that holds the key |
| `BIG_LLM_EFFORT` | `low` | Anthropic `output_config.effort` |
| `LLM_TIMEOUT_S` | `90` | per model call; a timeout counts as a failure and moves to the next model |
| `OLLAMA_URL` | `http://host.docker.internal:11434` | |
| `EMBEDDER` | `hashing` | `ollama:nomic-embed-text` or `sentence-transformers:<model>` (needs `INSTALL_ML=true`). Must match for ingestion and retrieval; `make reset` and re-ingest after changing it. |
| `RERANKER` | `lexical` | `cross-encoder:<model>`, needs `INSTALL_ML=true` |
| `INSTALL_ML` | `false` | build arg: installs `sentence-transformers` into the retrieval and ingestion images |
| `SEMANTIC_CACHE_THRESHOLD` | `0.95` | cosine similarity for a semantic cache hit |

The Anthropic adapter uses the official SDK with server-side refusal fallbacks on (`fallbacks="default"`), so a policy decline is retried by the API on a fallback model within the same call. Remove `fallbacks` in `services/api/api/llm/anthropic_llm.py` to turn that off.

## Ports

| Port | What | Exposed |
|---|---|---|
| 8000 | Kong proxy, the only public entry point | all interfaces |
| 8001 | Kong admin API | localhost |
| 8080 | API service directly (bypasses gateway) | localhost |
| 8081 | Retrieval service directly (`POST /v1/search`) | localhost |
| 9200 | OpenSearch | localhost |
| 6333 | Qdrant (dashboard at `/dashboard`) | localhost |
| 19092 | Redpanda Kafka API | localhost |
| 6379 | Redis (answer cache, research jobs) | localhost |
| 9090 / 3000 | Prometheus / Grafana (`observability` profile) | localhost |

## Repository layout

```
gateway/kong.yml             Kong declarative config: routes, key-auth, rate limits
services/api/                public API: /v1/ask, /v1/ws/ask, /v1/research, /v1/feedback; pipeline stages, providers,
                             research workflow and worker (same image)
services/retrieval/          POST /v1/search: BM25 + vectors, RRF, rerank
services/ingestion/          producer (JSONL -> Kafka) and worker (Kafka -> stores)
shared/                      article schema, corpus loader, chunking, embedder, store clients
data/articles/               corpus (synthetic and fictional)
tests/unit/                  no services needed
tests/integration/           against the running stack, through Kong
evals/                       golden and red-team sets, metrics, CI gate, Ragas script
observability/               Prometheus config, Grafana datasource and dashboard
loadtest/                    k6 script
scripts/                     dev.ps1 (Windows), corpus validator and converter, research client
docs/                        architecture, evaluation, scaling, corpus, walkthrough
```

## What has to be fetched on your machine

The build workspace for this repo has an allowlisted network, so these were not (or cannot be) fetched there:

- **Docker images and Python packages** are pulled by `make up` from Docker Hub and PyPI: `kong:3.9`, `opensearchproject/opensearch:2.19.1`, `qdrant/qdrant:v1.13.4`, `redpandadata/redpanda:v24.2.7`, `redis:7-alpine`, `python:3.11-slim`, and for the optional profiles `prom/prometheus:v3.2.1`, `grafana/grafana:11.5.2`, `grafana/k6:0.57.0`.
- **Ollama models**: `qwen2.5:7b`, `llama3.2`, `nomic-embed-text`. The Ollama adapters were tested against a fake Ollama API only, not a real one.
- **An Anthropic API key** for the big model, in `.env`. Without it the router skips the big model. The request shape was checked against the official SDK with a mock transport, not against the live API.
- **Optional Hugging Face models**, only for `sentence-transformers:` / `cross-encoder:` settings. Not tested in the build workspace.
- **Your real article corpus**, following [docs/CORPUS.md](docs/CORPUS.md). Only redistributable text belongs in this public repo.

## Phases

| Phase | Scope | Status |
|---|---|---|
| 0 | Repo, article format and validator | done |
| 1 | Compose stack, Kong gateway, `/v1/ask`, Kafka ingestion, hybrid retrieval | done |
| 2 | Small/big model, routing, fallback, circuit breaker, cache, pre/post processing, WebSocket | done |
| 3 | Evaluation: golden set, Ragas, citation check, CI gate, red-team set | done |
| 4 | Async research jobs, multi-agent, observability, load test, scaling notes | done |
| 5 | Docs polish, interview Q&A, walkthrough, corpus guide | done (the real corpus is yours to add) |

## Design decisions

- Services communicate over HTTP/JSON (gRPC is a documented trade-off, not implemented).
- Small local model via Ollama, big hosted model via API key, plus a mock LLM so tests and CI need no keys.
- Kong in DB-less mode: the whole gateway config is one reviewable file.
- OpenSearch for BM25, Qdrant for vectors, fused with RRF, then reranked.
- Redpanda as the Kafka-compatible broker for ingestion, research jobs, feedback and traces.
- Deterministic metrics gate CI; LLM judges run on demand.
- Python 3.11+, FastAPI, Docker Compose.
