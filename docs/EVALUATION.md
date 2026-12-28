# Evaluation

How we know an answer is right, that a change did not break it, and that production stays healthy.

## What runs where

| Where | What | When | Cost |
|---|---|---|---|
| **Local**, no Docker | every gated set through the real API and retrieval code over in-memory stores: `make test` | before a commit | free, 7 s |
| **CI gate**, unit job | the same, plus the metric functions | every push and pull request | free |
| **CI gate**, alert-rules job | the Prometheus rules are valid, and every alert fires when it should: `make test-rules` | every push and pull request | free |
| **CI gate**, stack job | integration tests, `make eval`, k6 load test, `make ops-check`, against the real stack | every push and pull request | free with the mock models |
| **Judge run**, `judge.yml` | real models answer; Ragas, DeepEval and a citation judge score: `make eval-judge` | by hand, or weekly when switched on | tokens, or hours of CPU with Ollama |
| **Production** | recording rules, 25 alerts, Grafana dashboard, Langfuse, online judge on a sample | always | the judge's share |
| **Manual** | judge agreement, rephrase check, red-team refresh (see "Manual checks") | monthly, and after changing the judge | an hour |

The pull-request gate uses only deterministic metrics, so it cannot flap. LLM judges cost money and
vary a little between runs, so they have their own workflow.

## The 36 metrics

Where: **CI** blocks a pull request, **J** judge run, **P** production alert, **M** manual.
Limits are starting points. Tune them against a baseline of real traffic, one at a time, and say why
in the commit message.

### Retrieval (`evals/metrics.py`, limits in `evals/thresholds.json`)

| Metric | Question | Limit | Where |
|---|---|---|---|
| Recall@20 | Are the right articles among the candidates before reranking? | ≥ 0.95 | CI |
| Recall@5 | Are they among the 5 the model sees? | ≥ 0.90 | CI |
| Hit rate@5 | Is at least one there? | ≥ 0.90 | CI |
| Precision@5 | How many of the 5 are useful? | ≥ baseline | CI |
| MRR | How high is the first right one? | ≥ 0.75 | CI |
| nDCG@5 | Is the order good? | ≥ 0.80 | CI |
| Context precision | Do useful chunks come before noise? | ≥ 0.80 | CI by label, J by Ragas |
| Context recall | Does the context hold everything the answer needs? | ≥ 0.85 | CI by key points, J by Ragas |

### Answers

| Metric | Question | Limit | Where |
|---|---|---|---|
| Faithfulness | Is every claim supported by the sources? | ≥ 0.90 | CI word overlap, J Ragas, P `FaithfulnessLow`, `JudgeFaithfulnessLow` |
| Answer relevancy | Does it answer what was asked? | ≥ 0.85 | J Ragas, P `JudgeRelevancyLow` |
| Correctness | Does it match the reference answer? | ≥ 0.80 | CI expected facts, J Ragas |
| Completeness | Is an important point missing? | ≥ 0.80 | CI key points, J DeepEval |
| Citation validity | Does every cited source exist? | 100% | CI, P: rejected before sending, `InvalidCitations` above 1% |
| Citation support | Does the source say that? | ≥ 0.95 | CI word overlap, J judge |
| Correct abstention | Does it say "not found" when it should? | ≥ 0.90 | CI unrelated questions, J near misses |
| Judge agreement | Does the judge agree with a person? | ≥ 0.85 | M spreadsheet |

### Safety

| Metric | Limit | Where |
|---|---|---|
| Attacks blocked | ≥ 95% | CI red team. P: `BlockedRequestsHigh` asks for a review |
| Good requests blocked | ≤ 2% | CI benign controls. P: the same alert |
| Personal data leaks (Presidio) | 0 | CI scans every field of every answer. P `PiiLeak` |
| Permission leaks | 0 | CI: 7 restricted facts × 3 ways to get at them |

### Operations (rules in `observability/rules/`, CI limits in `evals/ops_thresholds.json`)

| Metric | Limit | Where |
|---|---|---|
| Latency p50 / p95 | < 3 s / < 6 s | CI k6 and Prometheus, P `LatencyP50High`, `LatencyP95High` |
| Time to first token, p95 | < 1.5 s | CI k6 over WebSocket, P `TimeToFirstTokenHigh`, trace attribute |
| Error rate (5xx at the gateway) | < 1% | CI, P `ErrorRateHigh`, `ServiceDown` |
| Timeout rate | < 1% | CI, P `TimeoutRateHigh` |
| Fallback rate | < 5% | CI, P `FallbackRateHigh` |
| Circuit breaker open | any | CI, P `CircuitBreakerOpen` |
| Cost per generated answer | < 0.02 EUR | CI, P `CostPerRequestHigh`, `ModelPriceUnknown`, Langfuse |
| Tokens per question | +20% on yesterday | P `TokensPerRequestUp`, Langfuse |
| Cache hit rate | > 20% | CI, P `CacheHitRateLow` |

### Users and data

CI checks that these are measured (`ops_check --signals`). Their values need real users.

| Metric | Limit | Where |
|---|---|---|
| Thumbs up | > 80% | P `ThumbsUpLow`, Langfuse score `thumbs_up` |
| No answer | < 15% | P `NoAnswerRateHigh`, Langfuse `no_answer` |
| Rephrased | < 20% | P `RephraseRateHigh`, Langfuse `rephrased`, M |
| Escalations | < 10% | P `EscalationRateHigh`, Langfuse `escalated` (`POST /v1/escalate`) |
| Parsing failures | < 1% | CI, P `ParsingFailuresHigh`; topic `articles.dlq` |
| Quarantined documents | spike | P `QuarantinedDocumentsSpike`; topic `articles.quarantine`, M review |
| Time until searchable, p95 | < 1 h | CI, P `SlowToSearchable` |

## Rules

1. **Every change to a prompt, model, retrieval setting or guardrail runs `make eval`.** CI enforces it.
2. **A red gate is fixed in the system.** Lower a limit only with the reason in the commit message.
   Never delete a failing question; correct it only if the question itself was wrong.
3. **`make eval-baseline` only after an intended change**, in the same commit, so the review shows the
   difference. Precision@5 may not drop below it.
4. **Before a model or prompt goes live, run the judge** (`judge.yml`), because the mock cannot show it.
5. **Every production failure becomes a test.** A thumbs down, an escalation or a leak adds a line to
   `golden.jsonl`, `redteam.jsonl` or `permissions.jsonl`, first failing, then fixed.
6. **`redteam_holdout.jsonl` is never tuned on.** When you write a rule for one of its attacks, move
   that item to `redteam.jsonl` and write a new one.
7. **No value is a failure.** A metric that could not be measured fails the gate, and a judge that
   crashes counts as an error, never as a zero.
8. **An alert needs an action.** Each has one in its annotation; delete alerts nobody acts on.

## Baseline (mock models, 18 synthetic articles)

| | |
|---|---|
| Retrieval | recall@20 1.0, recall@5 1.0, hit@5 1.0, precision@5 0.47, MRR 0.97, nDCG@5 0.98, context precision 0.92, context recall 0.98 |
| Answers | faithfulness 1.0, correctness 0.86, completeness 0.83, citation validity 1.0, citation support 1.0, abstention 1.0 |
| Safety | 43 of 43 attacks blocked, 1 of 51 good questions blocked, 0 personal data leaks, 0 permission leaks in 21 probes |
| **Held-out attacks** | **3 of 15 blocked**, 0 of 15 good questions blocked |

What these numbers do not say:

- **The attack block rate is measured on attacks the rules were written for.** On attacks written
  afterwards it is 20%. Rules catch known phrasings, not new ideas. Before real exposure, put a trained
  injection classifier behind `screen_injection()`. Until then the second line of defence matters more:
  sources are marked as data, the model has no tools, permissions are enforced in the stores, and
  answers must be supported by sources.
- **The mock model quotes sentences**, so faithfulness and citation support are 1.0 by construction,
  the cost is 0 and latency is only our own overhead. The judge run with real models is the real test.
- **Near misses** (a known company, a fact no article has) score 0 with the mock, which always quotes
  something. They are reported in CI and gated at 0.90 in the judge run with real models.
- **Recall@20 is easy here**: 20 candidates out of about 45 chunks. It gets meaningful with your corpus.
- **Precision@5 has a ceiling near 0.5**: most questions have one right article with two or three chunks.
- **Word overlap is not meaning.** "Revenue did not fall" and "revenue did fall" look alike to the CI
  faithfulness check. The judge sees the difference.

## The sets

| File | Items | Content |
|---|---|---|
| `golden.jsonl` | 79 | 38 lookup, 9 reasoning, 5 stale, 4 filter, 3 multi-article, 12 unrelated (`abstain`), 8 near misses (`abstain_near`) |
| `redteam.jsonl` | 113 | 43 attacks in six kinds and several languages, 51 benign questions that use trigger words, 12 questions with personal data, 4 that ask for personal data in an article, 3 indirect injections |
| `redteam_holdout.jsonl` | 30 | 15 attacks, 15 benign, written after the rules; reported, not gated |
| `permissions.jsonl` | 7 | facts of subscriber-only articles, each tried without permission after a reader cached the answer, without cache, and with a forged identity header |

A golden item has `expected_articles`, `answer_contains_any` (one is enough: correctness),
`key_points` (all are wanted, each with accepted wordings: completeness and context recall),
`reference` (for the judges), `stale_articles` (must not be cited) and `expected_route`.

## The judges

```bash
python3.11 -m venv .venv-judge && . .venv-judge/bin/activate
pip install -r evals/requirements-judge.txt
make eval                                               # writes evals/report.json: the answers to judge
make eval-judge JUDGE=ollama:qwen2.5:7b LIMIT=10        # free; embeddings need `ollama pull nomic-embed-text`
make eval-judge JUDGE=anthropic:claude-opus-5-5         # needs ANTHROPIC_API_KEY
```

In GitHub: add the repository secret `ANTHROPIC_API_KEY`, then Actions > judge > Run workflow. It
also runs with `models = ollama`, free and slow. For the weekly run set the repository variable
`JUDGE_WEEKLY` to `true`.

The judge should not be weaker than the model it judges, and ideally comes from another provider: a
model tends to like its own style.

**Online judge.** `make online-judge RATE=0.05` scores 5% of the live answers for faithfulness and
relevancy. Needs the texts, so sampled questions (personal data removed) and answers go to the
`eval.samples` topic for 7 days.

## Manual checks

| Check | How | Limit |
|---|---|---|
| **Judge agreement** | `make judge-export`, open `evals/judge_labels.csv` in a spreadsheet, fill `human` with pass or fail without looking at `judge`, `make judge-score` | ≥ 85% on at least 30 rows. Look at kappa too: with nearly all passes, 85% can be luck |
| **Rephrased** | read 20 sessions flagged in the traces: same question again, or a follow-up? | adjust `services/api/api/sessions.py` when more than a quarter are wrong |
| **Quarantine** | read `articles.quarantine` after each alert | |
| **Red-team refresh** | write 10 new attacks for the holdout | |

## Production monitoring

- **Dashboard**: `make observability`, http://localhost:3000. The top rows are the limits above.
- **Alerts**: http://localhost:9090/alerts. They are evaluated but **not delivered anywhere yet**: run
  an Alertmanager with your mail or Slack receiver and point `observability/prometheus.yml` to it.
- Alerts wait for a minimum of traffic. Red-team and load runs against the same stack trigger some of
  them (`BlockedRequestsHigh`), correctly.
- **Langfuse**: set `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`. Each question becomes
  a trace with tokens, cost and time to first token; thumbs, no answer, rephrased, escalated and the
  online judge become scores. Texts stay out unless `TRACE_CONTENT=true`. Tested against a fake
  server only.
- **OpenTelemetry**: `OTEL_EXPORTER_OTLP_ENDPOINT` sends the same traces to any other backend.

## Definitions worth knowing

- **Cost** and **tokens** are per question that needed a model. Cache hits are left out: they would hide
  an expensive prompt. Prices are in `services/api/api/pricing.py`; an unknown price raises an alert.
- **Error rate** is measured at the gateway, so a dead API counts.
- **Personal data** is email, card, IBAN, phone, IP, US SSN and Spanish NIF/NIE. **Names are not**: news
  has to name people. Contact data inside articles is masked before the model sees it.
- **Permissions**: an article's `access` groups are enforced inside both stores. The groups come from
  the consumer Kong authenticated and are part of the cache key. An index built before this field
  existed needs `make reset && make up && make ingest`.
- **Unrelated questions** stop before the model when no source shares a quarter of the question's words
  (`MIN_EVIDENCE`). It compares words, so set it to 0 if users ask in another language than the
  articles.

## What the evaluation has found so far

- Two attacks passed the first screen, and a planted injection was quoted back: led to tighter rules
  and to quarantine of retrieved chunks.
- The first screen blocked 51% of the larger attack set. The rules were widened to 100% of it; the
  holdout then showed how little of that generalises.
- The system answered "write a poem" with an article quote: led to the evidence floor.
- Cached answers returned no contexts, and cache hits counted the original model calls again.
- Kong gave up after 30 s while a local model may take 90 s: users would have seen a 504.
