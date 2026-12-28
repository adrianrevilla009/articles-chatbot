"""Article format the corpus must follow.

This is the single source of truth for what an input article looks like.
Ingestion validates every line of data/articles/*.jsonl with `Article`, then
derives `Chunk` objects from it. Why each field exists:

- id            citation key; must be stable so a citation stays checkable
- body          stored verbatim; chunks keep char offsets into it so the
                postprocess service can verify a quote exists in the source
- published_at  recency ranking and stale-fact evaluation
- supersedes    marks older articles this one corrects (stale-answer tests)
- access        which reader groups may see the article (permission-leak tests)
- license       the repo is public, so only redistributable text is allowed
"""
from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field, field_validator

MIN_BODY_CHARS = 200


class Article(BaseModel):
    # --- required ---
    """One input article, exactly as a corpus line must look. Pydantic validates every field when an
    Article is built, so a bad line fails with a clear message instead of reaching the index.
    """
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,127}$")
    title: str = Field(min_length=3)
    body: str = Field(min_length=MIN_BODY_CHARS)
    url: str = Field(pattern=r"^https?://")
    source: str = Field(min_length=1)
    published_at: datetime
    license: str = Field(min_length=2)
    # --- optional ---
    language: str = Field(default="en", pattern=r"^[a-z]{2}$")
    authors: list[str] = Field(default_factory=list)
    section: str | None = None
    tags: list[str] = Field(default_factory=list)
    updated_at: datetime | None = None
    supersedes: list[str] = Field(default_factory=list)
    access: list[str] = Field(default_factory=lambda: ["public"], min_length=1)  # reader groups, any one is enough

    @field_validator("published_at", "updated_at")
    @classmethod
    def _must_be_utc(cls, v: datetime | None) -> datetime | None:
        # Naive timestamps make recency comparisons ambiguous, so reject them.
        if v is None:
            return v
        if v.tzinfo is None:
            raise ValueError("timestamp must include a timezone (use UTC, e.g. 2026-10-28T13:05:00Z)")
        return v.astimezone(timezone.utc)

    @field_validator("body")
    @classmethod
    def _no_html(cls, v: str) -> str:
        if "<html" in v.lower() or "<div" in v.lower():
            raise ValueError("body must be plain text, not HTML")
        return v


class Chunk(BaseModel):
    """Derived by ingestion, never supplied by the corpus author."""

    chunk_id: str  # "<article id>#<n>"
    article_id: str
    text: str  # == article.body[char_start:char_end], verbatim
    char_start: int  # offsets into Article.body, used by the quote check
    char_end: int
    # Article metadata is copied onto each chunk so retrieval can filter and
    # cite without a second lookup.
    title: str
    url: str
    source: str
    published_at: datetime
    license: str
    language: str = "en"
    authors: list[str] = Field(default_factory=list)
    section: str | None = None
    tags: list[str] = Field(default_factory=list)
    updated_at: datetime | None = None
    supersedes: list[str] = Field(default_factory=list)
    access: list[str] = Field(default_factory=lambda: ["public"])
    # Filled by the ingestion worker; not stored in OpenSearch, only in Qdrant.
    embedding: list[float] | None = None
