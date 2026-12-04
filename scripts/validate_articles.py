"""Validate data/articles/*.jsonl against the Article schema.

Usage: python scripts/validate_articles.py [path ...]
Exit code 1 if any line is invalid or ids are duplicated / dangling.
Run this on your corpus before ingestion: it reports file:line for every error.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.corpus import load_corpus  # noqa: E402


def main(paths: list[Path]) -> int:
    """Validate the given files or directories and print every error. Returns 1 if any were found."""
    report = load_corpus(paths)
    for e in report.errors:
        print(f"ERROR {e}")
    print(f"{len(report.articles)} valid articles, {len(report.errors)} errors")
    return 1 if report.errors else 0


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]] or [Path("data/articles")]
    sys.exit(main(args))
