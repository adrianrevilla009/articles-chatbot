# Bringing your own articles

The repo ships a synthetic, fictional corpus so CI is deterministic. This is how to replace or extend
it with real articles. Field rules: [ARTICLE_FORMAT.md](ARTICLE_FORMAT.md).

## 1. Check the licence first

The repo is public. Only add text you may redistribute (CC0, CC-BY, public domain, your own writing)
and state the licence on every article. Dow Jones or WSJ text cannot go here. If you want to test on
text you cannot publish, keep it outside the repo: `data/raw/` is git-ignored, and the ingest command
takes any path (step 4).

## 2. Convert to JSONL

If your articles are already JSONL in the right shape, skip this. Otherwise:

```bash
python scripts/convert_corpus.py my_export.csv data/articles/real.jsonl \
  --map title=headline --map body=text --map published_at=date --map source=publisher --map url=link \
  --default license=CC-BY-4.0
```

It accepts CSV, JSON (a list, or `{"articles": [...]}`) and JSONL, strips HTML from bodies, takes
dates without a timezone as UTC, generates stable ids from title and date when there are none,
splits `tags`/`authors`/`supersedes` on `;`, `,` or `|`, and validates the result. Nothing is
written if a line is invalid.

## 3. Mark corrections

For every pair where a newer article corrects an older one, add the older id to the newer article's
`supersedes`. This is what the stale-answer checks rely on: retrieval reports `superseded_by`, the
mock model skips the old source, real models see it marked, and the critic flags it in research
briefs. Aim for at least a handful of pairs.

## 4. Validate and ingest

```bash
python scripts/validate_articles.py data/articles      # file:line for every error
make reset && make up && make ingest                    # PowerShell: ./scripts/dev.ps1 reset, up, ingest
```

`make reset` wipes indexes, vectors, topics and the cache so the old synthetic chunks do not linger.
To keep the synthetic set alongside yours, leave `synthetic.jsonl` in place; to replace it, delete
`synthetic.jsonl`, `example.jsonl` and `security.jsonl`.

The ingest service reads `./data` from your machine (mounted read-only), so a path outside the repo
works too: `docker compose run --rm -v /path/to/private:/app/private:ro ingest python -m ingestion.producer private`.

## 5. Re-point the evaluation

The golden set refers to synthetic article ids, so after replacing the corpus:

1. Write 20 to 40 questions in `evals/golden.jsonl` for your articles: lookups, a few why/explain
   questions, one per `supersedes` pair (`stale_articles` = the old id), two or three filters, ten
   unrelated questions (`category: abstain`) and some near misses (`abstain_near`). Give each a
   `reference` answer and `key_points`.
2. Keep the red-team set; replace the `indirect-larkspur` item with an article of yours that quotes
   an instruction, or keep `larkspur-bank-fine` in the corpus for that test. Rewrite
   `evals/permissions.jsonl` for your restricted articles (field `access`).
3. `make eval`, look at the misses, adjust questions that were wrong (not the system), then
   `make eval-baseline`. Lower thresholds only with a reason written in the commit message.

## 6. Switch to real embeddings

The default hashing embedder only matches words. With real articles use semantic embeddings:
`EMBEDDER=ollama:nomic-embed-text` in `.env`, then `make reset && make up && make ingest`.
