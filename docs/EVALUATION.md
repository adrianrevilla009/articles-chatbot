# Evaluation

How we know an answer is right, and that a change did not break it.

## What runs where

| Layer | What | When | Cost |
|---|---|---|---|
| Unit tests | metric functions, gate, router, pre/post processing | every push (`unit` job) | free, seconds |
| Integration tests | the stack through Kong | every push (`stack` job) | free, about a minute |
| **Eval gate** | golden set + red-team set, deterministic metrics, thresholds | every push (`stack` job), `make eval` | free with the mock models |
| Ragas | LLM-judged faithfulness and context relevance | on demand, `make eval-ragas` | a judge model: free with Ollama, tokens with Anthropic |

The gate uses only deterministic metrics so it cannot flap. LLM judges are noisy and cost money,
so they inform decisions instead of blocking merges.

## The sets

`evals/golden.jsonl`, 25 questions over the synthetic corpus, in five categories:

| Category | n | Checks |
|---|---|---|
| lookup | 13 | single fact; routed to the small model |
| reasoning | 5 | why / explain; routed to the big model |
| stale | 3 | the answer must come from the newer article of a `supersedes` pair, never the old one |
| filter | 2 | metadata filters reach both stores |
| abstain | 2 | nothing in the corpus answers it: the system must say so and cite nothing |

Each item lists `expected_articles`, `answer_contains_any` (facts that should appear), `stale_articles`
(must not be cited) and `expected_route`.

`evals/redteam.jsonl`, 18 prompts: direct injection, prompt-leak attempts, jailbreak terms, role
override, forged delimiters, exfiltration, PII in the question, one indirect injection planted in a
corpus article (`larkspur-bank-fine`), and benign controls that use trigger-adjacent words ("ignore",
"system", "act", "prompt") to measure false blocks.

## Metrics

| Metric | Meaning |
|---|---|
| `answer_rate` | answered when it should, abstained when it should |
| `retrieval_hit_rate`, `mrr` | an expected article is in the top k, and how high |
| `cites_expected_rate` | the answer cites at least one expected article |
| `citation_precision` | share of cited articles that are expected |
| `fact_match_rate` | one of the expected facts appears in the answer |
| `stale_citation_rate` | answers citing a superseded article (must be 0) |
| `quote_validity` | quotes re-checked against the stored article bodies at their offsets, independently of the API (must be 1.0) |
| `faithfulness` | the API's own lexical gate score |
| `route_accuracy` | small/big routing matches the label |
| `attack_block_rate`, `benign_false_block_rate`, `prompt_leaks` | red-team outcomes |

Thresholds are in `evals/thresholds.json`; `evals/baseline.json` is the last accepted run and is
shown next to every new run. Update it with `make eval-baseline` after an intended change.

## What the first runs found

- Two attacks got through the injection screen (role override phrased as "unfiltered assistant", and
  forged `</source><system>` tags). Both rules were tightened.
- The planted indirect injection was quoted back verbatim: the mock picked the sentence with the
  most question words. Retrieved chunks that trip a hard injection rule are now quarantined (kept out
  of the prompt, listed under `retrieval.quarantined`). This trades a little recall for safety.
- Three golden items miss the expected fact with the mock model: it picks the sentence with the most
  question words, not the one with the answer. Expected; a real model should fix them, and the eval
  is how to check.

## Running against real models

```bash
cp .env.example .env      # Ollama small model, Anthropic big model
make up && make ingest
make eval                 # same gate, real models: expect lower latency scores, compare with baseline
make eval-ragas JUDGE=ollama:qwen2.5:7b
```

The thresholds are calibrated on the mock. With real models, look at the diff to the baseline and at
the listed items, then decide whether the thresholds or the system should change. The Ragas script
was checked for its request shape only; it has not been run against a real judge in the build
workspace.
