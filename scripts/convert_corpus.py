"""Convert a CSV, JSON or JSONL export of articles into the corpus JSONL format, then validate it.

    python scripts/convert_corpus.py my_articles.csv data/articles/real.jsonl \\
        --map title=headline --map body=text --map published_at=date \\
        --default source="Example News" --default license=CC-BY-4.0

--map target=column   rename an input column to a corpus field (repeatable)
--default field=value value for a field when the input has none (repeatable)
Missing ids are generated from the title and date (stable across runs). HTML tags are stripped
from the body, and dates without a timezone are taken as UTC. The output is then checked with the
same rules as ingestion; nothing is written if any line is invalid unless --keep-invalid is given.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.article_schema import Article  # noqa: E402
from shared.corpus import load_corpus  # noqa: E402

LIST_FIELDS = ("authors", "tags", "supersedes", "access")


def read_rows(path: Path) -> list[dict]:
    """Load rows from a CSV, JSON (a list, or an object with an "articles" list) or JSONL file."""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".csv":
        return list(csv.DictReader(text.splitlines()))
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    return data if isinstance(data, list) else data.get("articles", [])


def slug(s: str, n: int = 60) -> str:
    """ASCII, lowercase, hyphen-separated version of ``s``, at most ``n`` characters. Used to make
    ids.
    """
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")[:n].strip("-")


def clean_body(s: str) -> str:
    """Turn an HTML or messy text body into plain text: paragraph breaks kept, tags and entities
    removed.
    """
    s = re.sub(r"<\s*(br|/p)\s*/?>", "\n\n", s, flags=re.I)
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n\s*\n\s*", "\n\n", s).strip()


def iso_utc(v: str) -> str:
    """Parse an ISO date-time and return it in UTC with a Z suffix. Dates without a timezone are
    taken as UTC.
    """
    dt = datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def convert(row: dict, mapping: dict[str, str], defaults: dict[str, str]) -> dict:
    """Map one input row to a corpus article: rename columns, fill defaults, split list fields,
    normalise dates, clean the body, and make an id if missing.
    """
    out = {target: row.get(col) for target, col in mapping.items()}
    for k, v in row.items():
        out.setdefault(k, v)
    for k, v in defaults.items():
        if not out.get(k):
            out[k] = v
    for k in LIST_FIELDS:
        if isinstance(out.get(k), str):
            out[k] = [x.strip() for x in re.split(r"[;|,]", out[k]) if x.strip()]
    for k in ("published_at", "updated_at"):
        if out.get(k):
            out[k] = iso_utc(str(out[k]))
    if out.get("body"):
        out["body"] = clean_body(str(out["body"]))
    if not out.get("id") and out.get("title"):
        out["id"] = slug(f"{out['title']} {str(out.get('published_at', ''))[:10]}")
    # keep only corpus fields, in schema order; input columns that were mapped or unknown are dropped
    return {k: out[k] for k in Article.model_fields if out.get(k) not in (None, "", [])}


def main() -> int:
    """Command-line entry point: convert, write the JSONL, then validate it with the same rules as
    ingestion.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--map", action="append", default=[])
    ap.add_argument("--default", action="append", default=[])
    ap.add_argument("--keep-invalid", action="store_true")
    a = ap.parse_args()
    mapping = dict(m.split("=", 1) for m in a.map)
    defaults = dict(d.split("=", 1) for d in a.default)
    rows = [convert(r, mapping, defaults) for r in read_rows(a.src)]
    tmp = a.dst.with_suffix(".tmp.jsonl")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    report = load_corpus([tmp])
    for e in report.errors:
        print("ERROR", e.replace(str(tmp), str(a.dst)))
    if report.errors and not a.keep_invalid:
        tmp.unlink()
        print(f"{len(report.errors)} errors; nothing written (fix the input or pass --keep-invalid)")
        return 1
    tmp.replace(a.dst)
    print(f"wrote {len(rows)} articles to {a.dst} ({len(report.errors)} invalid)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
