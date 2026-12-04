# articles-chatbot

A small, production-shaped reference implementation of a news and business Q&A assistant that answers with verifiable citations. It exists to make the production side of LLM systems concrete: hybrid retrieval, model routing and fallback, resilience, caching, async processing, and above all **evaluation** (how do you know an answer is right, and that a change did not break it).

> Status: work in progress. Phase 0 (article format) is done; the service stack is built phase by phase.

## Planned architecture

```
client -> gateway (key, rate limit) -> API (FastAPI)
            -> preprocess (PII, injection screen, difficulty router)
            -> cache (Redis, exact + semantic)
            -> retrieval (OpenSearch BM25 + Qdrant vectors, RRF fusion, rerank)
            -> LLM gateway (small vs big model, fallback, circuit breaker)
            -> postprocess (citation check, faithfulness gate, degraded mode)
         events (Kafka): ingestion, async research jobs, feedback, traces
```

Endpoints (planned): `POST /v1/ask`, `WS /v1/ws/ask` (stage events and tokens), `POST /v1/research` (async job), `POST /v1/feedback`.

## Phases

| Phase | Scope | Status |
|---|---|---|
| 0 | Repo, article format and validator | done |
| 1 | Compose stack, gateway, `/v1/ask`, Kafka ingestion, hybrid retrieval | next |
| 2 | Small/big model, routing, fallback, circuit breaker, cache, pre/post processing, WebSocket | |
| 3 | Evaluation: golden set, Ragas, citation check, CI gate, red-team set | |
| 4 | Async research jobs, multi-agent, observability, load test, scaling notes | |
| 5 | Docs polish, interview Q&A, real article corpus | |

## Corpus

Articles are JSONL files in `data/articles/`. See [docs/ARTICLE_FORMAT.md](docs/ARTICLE_FORMAT.md) for the required fields, then validate:

```bash
pip install -r requirements-dev.txt
python scripts/validate_articles.py data/articles
```

## Design decisions

- Services communicate over HTTP/JSON (gRPC is a documented trade-off, not implemented).
- Small local model via Ollama, big hosted model via API key, plus a mock LLM so tests and CI need no keys.
- Python 3.11+, FastAPI, Docker Compose.
