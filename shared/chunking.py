"""Split an article body into chunks that keep exact offsets into the body.

Invariant (tested): for every chunk, ``body[chunk.char_start:chunk.char_end] == chunk.text``.
That is what lets a later stage prove a quoted span really appears in the cited source.

Strategy: paragraphs (blank-line separated) are packed greedily up to ``max_chars``.
A paragraph longer than ``max_chars`` is cut into windows on whitespace, with overlap,
so no sentence is lost at a boundary.
"""
from __future__ import annotations

import re

from shared.article_schema import Article, Chunk

DEFAULT_MAX_CHARS = 500
DEFAULT_OVERLAP = 80

_PARAGRAPH = re.compile(r"\S(?:.*?\S)?(?=\s*\n\s*\n|\s*$)", re.S)


def _paragraph_spans(body: str) -> list[tuple[int, int]]:
    """Return (start, end) offsets of every paragraph, where paragraphs are separated by blank
    lines.
    """
    return [(m.start(), m.end()) for m in _PARAGRAPH.finditer(body)]


def _window_spans(body: str, start: int, end: int, max_chars: int, overlap: int) -> list[tuple[int, int]]:
    """Cut [start, end) into windows of at most max_chars, breaking on whitespace."""
    spans: list[tuple[int, int]] = []
    pos = start
    while pos < end:
        stop = min(pos + max_chars, end)
        if stop < end:
            # Not the last window: move the cut back to the last space, but not further back than
            # half a window, so one very long word cannot make windows tiny.
            cut = body.rfind(" ", pos + max_chars // 2, stop)
            if cut != -1:
                stop = cut
        spans.append(_trim(body, pos, stop))
        if stop >= end:
            break
        # The next window starts `overlap` characters before this one ended, so a sentence cut at
        # the boundary appears whole in at least one window. `pos + 1` guarantees progress.
        nxt = max(stop - overlap, pos + 1)
        # start the next window on a word boundary
        while nxt < stop and not body[nxt - 1].isspace():
            nxt += 1
        pos = nxt
    return spans


def _trim(body: str, start: int, end: int) -> tuple[int, int]:
    """Shrink a span so it starts and ends on non-whitespace. Offsets stay exact."""
    while start < end and body[start].isspace():
        start += 1
    while end > start and body[end - 1].isspace():
        end -= 1
    return start, end


def chunk_spans(body: str, max_chars: int = DEFAULT_MAX_CHARS, overlap: int = DEFAULT_OVERLAP) -> list[tuple[int, int]]:
    """Return the (start, end) offsets of every chunk in ``body``. Short paragraphs are packed
    together until adding the next one would pass ``max_chars``; a paragraph that is too long on
    its own is cut into overlapping windows.
    """
    spans: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = None
    # `cur` is the chunk being filled with whole paragraphs; `spans` collects finished chunks.
    for p_start, p_end in _paragraph_spans(body):
        if p_end - p_start > max_chars:
            # Paragraph too long for one chunk: close the current chunk, then window the paragraph.
            if cur:
                spans.append(cur)
                cur = None
            spans.extend(_window_spans(body, p_start, p_end, max_chars, overlap))
        elif cur and p_end - cur[0] <= max_chars:
            # Fits: extend the current chunk to the end of this paragraph. The span covers the blank
            # lines between paragraphs too, so body[start:end] stays an exact slice.
            cur = (cur[0], p_end)
        else:
            # Does not fit: close the current chunk and start a new one with this paragraph.
            if cur:
                spans.append(cur)
            cur = (p_start, p_end)
    if cur:
        spans.append(cur)
    return spans


def chunk_article(article: Article, max_chars: int = DEFAULT_MAX_CHARS, overlap: int = DEFAULT_OVERLAP) -> list[Chunk]:
    """Turn an Article into Chunk objects: one per span, with ids ``<article id>#<n>`` and the
    article metadata copied onto each chunk.
    """
    meta = article.model_dump(exclude={"id", "body"})
    return [
        Chunk(
            chunk_id=f"{article.id}#{n}",
            article_id=article.id,
            text=article.body[start:end],
            char_start=start,
            char_end=end,
            **meta,
        )
        for n, (start, end) in enumerate(chunk_spans(article.body, max_chars, overlap))
    ]
