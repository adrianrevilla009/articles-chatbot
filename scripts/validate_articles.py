"""Validate data/articles/*.jsonl against the Article schema.

Usage: python scripts/validate_articles.py [path ...]
Exit code 1 if any line is invalid or ids are duplicated / dangling.
Run this on your corpus before ingestion: it reports file:line for every error.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import ValidationError  # noqa: E402

from shared.article_schema import Article  # noqa: E402


def main(paths: list[Path]) -> int:
    files = [f for p in paths for f in (sorted(p.glob("*.jsonl")) if p.is_dir() else [p])]
    ids: dict[str, str] = {}
    supersedes: list[tuple[str, str, str]] = []
    errors = 0
    total = 0
    for f in files:
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            where = f"{f}:{n}"
            try:
                art = Article.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as e:
                print(f"ERROR {where}: {e}")
                errors += 1
                continue
            total += 1
            if art.id in ids:
                print(f"ERROR {where}: duplicate id {art.id!r} (first seen at {ids[art.id]})")
                errors += 1
            ids[art.id] = where
            supersedes += [(art.id, s, where) for s in art.supersedes]
    for owner, target, where in supersedes:
        if target not in ids:
            print(f"ERROR {where}: {owner!r} supersedes unknown id {target!r}")
            errors += 1
    print(f"{total} valid articles, {errors} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]] or [Path("data/articles")]
    sys.exit(main(args))
