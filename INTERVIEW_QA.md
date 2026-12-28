# Interview Q&A

Questions this project is built to answer, with the answer and where to see it in the code. Grouped
by the design round and the evaluation questions.

## System design

**Walk me through a request.**
Kong checks the API key, rate limit and size, and stamps a request id. The API scrubs PII, screens
for prompt injection, and labels the question small or big. The cache answers exact or near-duplicate
questions. Otherwise retrieval runs BM25 (OpenSearch) and vector search (Qdrant) in parallel, fuses
with RRF, reranks, and marks superseded articles. The router calls the small model, falling back
along a chain with circuit breakers. Postprocess verifies citations and quotes and gates on
faithfulness; a failed small-model answer is retried once on the big model, then degraded to
sources only. `services/api/api/pipeline.py` is the whole flow in one function.

**Why hybrid search instead of only vectors?**
News questions are full of names, tickers and numbers ("Q3", "4.25 percent", "Terra SUV"), where
BM25 is precise and embeddings are fuzzy; paraphrased questions are the reverse. RRF combines the two
by rank, so there is no score calibration between BM25 and cosine. The eval reports retrieval hit
rate and MRR to show it works (`evals/metrics.py`).

**Why rerank after fusion?**
Fusion decides which 20 candidates are worth a closer look; the reranker orders them with the query
and the chunk side by side. A cross-encoder is the production choice; the default lexical reranker
keeps CI deterministic. Swapping is one env var (`RERANKER`).

**How do you handle stale facts?**
Corrections are data: an article lists the ids it `supersedes`. Retrieval returns `superseded_by`
for every hit, the prompt marks superseded sources, the mock skips them when the correction is also
retrieved, and the critic flags them in research briefs. Old articles stay searchable on purpose. The
eval has a stale category and a hard threshold of zero stale citations.

**Why is the cache keyed by corpus version?**
A cached answer that ignores a correction is worse than a miss. The ingestion worker increments a
version after every batch, and every cache key includes it, so new articles invalidate everything.
Coarse, but always correct; per-article invalidation would need a reverse index from articles to
cached answers.

**Why Kafka for ingestion?**
It decouples publishers from indexing speed, gives replay (re-index from the topic), ordering per
article (keyed by id), a dead-letter topic for bad lines, and consumer groups to scale workers. The
same broker carries research jobs, feedback and trace events.

**Why HTTP/JSON and not gRPC between services?**
Two internal hops, small payloads, and readability during debugging and interviews mattered more
than serialization speed. gRPC would pay off with many internal calls, streaming between services, or
strict contracts across teams.

**Why are preprocess, cache, router and postprocess in the API process rather than services?**
They are separate modules with narrow interfaces, so splitting is a deployment change. Keeping them
together saves a network hop per stage and memory on a laptop. The first one worth splitting is the
LLM gateway, when several applications share models and budgets.

## LLM layer and resilience

**How do you route between a small and a big model?**
Rules (`services/api/api/preprocess.py`): lookups go small; why/compare/explain, multi-part or long
questions go big. Every response carries the route and the reasons, and the eval measures route
accuracy. A learned classifier would replace the rules behind the same function once there is labeled
traffic (the `traces` topic plus `feedback`).

**What happens when the model provider is down?**
Each model has a circuit breaker: after three consecutive failures it is skipped for 30 seconds,
then one trial call decides. The router walks the chain (small, fallback, big or the reverse). If
every model fails, the answer degrades to the retrieved sources without a summary, with
`mode: degraded` and every attempt listed. `make status` shows breaker states.

**Why does a refusal not trip the breaker?**
A refusal means the provider is healthy and declined this request. Counting it would take a healthy
model out of rotation because of one prompt. The router moves on to the next model instead.

**How does streaming interact with fallback?**
Fallback only happens before the first token. After that, switching models would splice two answers.
If the streamed answer then fails the gate, the final event says `degraded` and the client replaces
the text.

**How do you keep costs down?**
In order: the cache, routing lookups to the local model, small contexts (5 chunks of up to 500
characters), low effort on the hosted model, and the gate escalating only failed answers. The
`traces` topic records every model attempt, so cost per mode and route is a query away.

## Evaluation

**How do you know an answer is right?**
Three layers. Every answer: citations must point at given sources, quotes must be verbatim (their
offsets are computed and re-checkable), and each sentence must be supported by the cited text
(`postprocess.py`). Every change: the golden set with deterministic metrics gates CI. On demand:
Ragas and DeepEval with an LLM judge, also on a sample of live answers. After the deploy: an alert for
every limit.

**Why is the CI gate deterministic?**
A gate that flaps gets ignored or disabled. Exact metrics (quote at its offsets, stale citation,
expected article cited, attack blocked) cannot flap. LLM judges are useful but noisy and cost money,
so they inform decisions instead of blocking merges.

**What is in the golden set and how did you build it?**
79 questions across lookup, reasoning, stale, filter, multi-article, unrelated and near miss, each with
expected articles, acceptable facts, key points, a reference answer, stale articles that must not be cited, and the expected route
(`evals/golden.jsonl`). It is written against a synthetic corpus so the expected answers are known
exactly. With real traffic, new items come from degraded and low-rated traces.

**How do you measure retrieval separately from generation?**
Recall@20 before the reranker, then recall@5, precision@5, MRR and nDCG@5 after it, before any model is
involved. High recall@20 with low recall@5 means the reranker is the problem. If those drop,
generation metrics are not worth reading.

**What did the evaluation catch?**
On the first run, two injection attempts got through the screen and an indirect injection planted in
an article was quoted back. Both were fixed (tighter rules, quarantining chunks that carry hard-rule
patterns) and are now regression tests. `docs/EVALUATION.md` has the details.

**How do you evaluate abstention?**
With its own limit (at least 90%), so good answers cannot hide it. 12 unrelated questions must end as
`abstained` or `no_sources` without citations. 8 near misses ask for a fact no article has about a company
that is covered; only a model that reads can pass those, so they are gated in the run with real models.

**Who judges the judge?**
A person labels at least 30 verdicts in a spreadsheet; agreement must be 85%, and Cohen's kappa shows
whether that is more than luck.

**What do you alert on in production?**
Latency p95, first token, errors, timeouts, fallbacks, open breaker, cost, tokens against yesterday, cache
hits, thumbs, no answer, rephrased, escalations, faithfulness, personal data, parsing failures, quarantine
and time until searchable. Each alert has a minimum of traffic, an action, and a test.

**How do you test permissions?**
Seven facts of restricted articles, asked by someone without access after a reader has cached the answer,
without cache, and with a forged identity. A control checks that the reader does find them. The filter runs
inside both stores, so later stages cannot leak what they never see.

**How would you evaluate with real models whose output varies?**
Keep the deterministic gate (it still applies), add Ragas runs on a fixed sample, run each
configuration several times, and compare distributions to the baseline rather than single numbers.

## Safety

**How do you defend against prompt injection?**
Direct: rule-based screen on the question, hard rules block outright, two soft rules block. Indirect:
retrieved chunks that trip a hard rule are quarantined, and sources are wrapped in `<source>` tags
with a system prompt that says they are data. The red-team set measures attack block rate and the
false-block rate on benign questions that use trigger words.

**What happens to PII?**
Presidio finds it before anything else runs (email, phone, card, IBAN, IP, national ids), so it never
reaches the cache, logs, trace events or a hosted model. The response says which types were
redacted.

## Operations and scale

**What would you watch in production?**
Degraded rate, gate failure rate, breaker states, cache hit ratio, p95 per stage, and model calls by
outcome (Grafana dashboard in `observability/`). Weekly: the eval on real-model configuration and
the distribution of feedback ratings by route.

**How does it scale?**
Kong, API and retrieval are stateless: add replicas (move rate-limit counters and breaker state to
Redis). Kafka partitions bound worker parallelism. OpenSearch and Qdrant scale by shards and
replicas. The real bottleneck is model serving: one CPU request at a time for a local 7B model,
which is why cache and routing come first. `docs/SCALING.md` has the measured overhead (p95 34 ms
without model time) and a table per component.

**Why is research asynchronous?**
A research brief takes several model calls. Holding an HTTP connection open for minutes ties up the
gateway and the client and breaks on any timeout. A job id, a queue and a worker make it retryable,
observable and scalable on its own.

**Why a fixed multi-agent workflow and not an autonomous agent loop?**
Bounded cost (1 + n + 1 model calls), reproducible runs, and every finding goes through the same
checks as a chat answer. The cost is flexibility: it cannot decide to search again when a finding is
weak. The next step would be a loop with a call budget and the critic deciding when to stop.

## Trade-offs to bring up yourself

- The lexical faithfulness gate is a proxy; it misses paraphrased hallucinations that reuse source
  words. Ragas runs show where it disagrees.
- Quarantining injected chunks loses legitimate text in the same chunk.
- Rule-based routing and injection screens are explainable and cheap but brittle; both are measured.
- Corpus-version cache invalidation drops every cached answer on any ingestion.
- Single-node OpenSearch with security off, keys in a config file: local development only.
