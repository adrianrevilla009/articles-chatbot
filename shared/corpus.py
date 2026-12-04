"""Read and validate JSONL corpus files. Used by the validator script and the producer."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from shared.article_schema import Article


@dataclass
class CorpusLine:
    """One line of a corpus file: where it came from, the raw text, and either the parsed article or
    the error.
    """
    where: str  # "file:line"
    raw: str
    article: Article | None = None
    error: str | None = None


@dataclass
class CorpusReport:
    """Result of loading a corpus: every line plus corpus-level errors (duplicate ids, missing
    supersedes targets).
    """
    lines: list[CorpusLine] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def articles(self) -> list[Article]:
        """The valid articles, in file order."""
        return [ln.article for ln in self.lines if ln.article is not None]


def iter_files(paths: list[Path]) -> list[Path]:
    """Expand each path into the JSONL files to read: a directory gives its *.jsonl files, a file
    gives itself.
    """
    return [f for p in paths for f in (sorted(p.glob("*.jsonl")) if p.is_dir() else [p])]


def load_corpus(paths: list[Path]) -> CorpusReport:
    """Validate every line, then check corpus-level rules (unique ids, supersedes targets exist)."""
    report = CorpusReport()
    seen: dict[str, str] = {}
    for f in iter_files(paths):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            ln = CorpusLine(where=f"{f}:{n}", raw=line)
            report.lines.append(ln)
            try:
                ln.article = Article.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as e:
                ln.error = str(e)
                report.errors.append(f"{ln.where}: {e}")
                continue
            if ln.article.id in seen:
                ln.error = f"duplicate id {ln.article.id!r} (first seen at {seen[ln.article.id]})"
                report.errors.append(f"{ln.where}: {ln.error}")
                ln.article = None
                continue
            seen[ln.article.id] = ln.where
    for ln in report.lines:
        if ln.article is None:
            continue
        for target in ln.article.supersedes:
            if target not in seen:
                report.errors.append(f"{ln.where}: {ln.article.id!r} supersedes unknown id {target!r}")
            elif target == ln.article.id:
                report.errors.append(f"{ln.where}: {ln.article.id!r} supersedes itself")
    return report
