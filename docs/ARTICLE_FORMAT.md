# Article format

The corpus is one JSON object per line (JSONL, UTF-8) in `data/articles/*.jsonl`.
The schema lives in [`shared/article_schema.py`](../shared/article_schema.py) and is enforced at ingestion.

Check your files before ingesting:

```bash
pip install -r requirements-dev.txt
python scripts/validate_articles.py data/articles   # prints file:line for every error
```

## Fields

| Field | Required | Type | Why the system needs it |
|---|---|---|---|
| `id` | yes | unique, stable, `[a-z0-9._-]`, 3-128 chars | Citation key. Never reuse an id, so old citations stay checkable. |
| `title` | yes | string | Shown in answers; used by the reranker. |
| `body` | yes | plain text, 200+ chars, no HTML | What gets chunked, embedded and quote-checked. Stored verbatim. |
| `url` | yes | `http(s)://...` | Returned in every citation. |
| `source` | yes | string | Publisher name, for filtering and display. |
| `published_at` | yes | ISO 8601 with timezone, e.g. `2026-10-28T13:05:00Z` | Recency ranking and stale-fact tests. Naive timestamps are rejected. |
| `license` | yes | string, e.g. `CC-BY-4.0`, `CC0-1.0`, `public-domain` | The repo is public: only redistributable text belongs here. |
| `language` | no | ISO 639-1, default `en` | Analyzer choice in OpenSearch. |
| `authors` | no | list of strings | Display. |
| `section` | no | string (`markets`, `tech`, ...) | Metadata filter at retrieval time. |
| `tags` | no | list of strings | Metadata filter and evaluation slicing. |
| `updated_at` | no | ISO 8601 with timezone | When the article was revised. |
| `supersedes` | no | list of article ids | Older articles this one corrects. Must point to ids that exist. Drives the stale-answer tests. |
| `access` | no | list of reader groups, default `["public"]` | Who may see the article. A reader needs one of the groups. Groups per API consumer: `ACCESS_GROUPS` (`services/api/api/access.py`). |

Example: [`data/articles/example.jsonl`](../data/articles/example.jsonl) (fictional, CC0; delete it when you add the real corpus).

## What ingestion derives (do not supply)

Each article is split into chunks. Every chunk gets `chunk_id` (`<article id>#<n>`), `text`,
`char_start`/`char_end` offsets into `body`, the embedding, and a copy of the article metadata.
Chunks are paragraphs packed up to 500 characters; a longer paragraph is cut into windows on whitespace with 80 characters of overlap (`shared/chunking.py`).
The offsets are what let the postprocess service confirm that a quoted span really appears in the cited source.

## Corpus guidelines

- Only text you are allowed to redistribute, with the licence stated per article. Dow Jones / WSJ text cannot go in this public repo.
- Include some pairs where a newer article contradicts an older one (set `supersedes`), so stale answers can be detected.
- Avoid near-duplicates unless deliberate; they inflate retrieval scores.
- Keep articles self-contained. Plain paragraphs separated by blank lines chunk best.
