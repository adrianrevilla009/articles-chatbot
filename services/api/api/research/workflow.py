"""Multi-agent research workflow.

    planner      splits a topic into sub-questions (LLM, or a retrieval-based heuristic)
    researchers  answer each sub-question in parallel through the normal /v1/ask pipeline, so every
                 finding has passed the same citation and faithfulness checks as a chat answer
    critic       rejects findings that were not generated, flags superseded sources and duplicates
    writer       writes a brief over the accepted findings' sources (LLM, checked by the same gate),
                 or falls back to a deterministic list of findings with renumbered citations

The agents run in a fixed order chosen by code, not by a model deciding its next step. That keeps
cost bounded (1 + n + 1 model calls) and runs reproducible; an open-ended agent loop is the
trade-off discussed in docs/SCALING.md.
"""
from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from api.llm.base import Source
from api.postprocess import check_answer
from api.router import AllModelsFailed, ModelRouter
from shared.embedding import tokenize

AskFn = Callable[[str, dict], Awaitable[dict]]
SearchFn = Callable[[str, int, dict], Awaitable[list[dict]]]
Progress = Callable[[str, dict], Awaitable[None]]

PLANNER_SYSTEM = (
    "You plan research over a news archive. Split the user's topic into at most {n} short, "
    "self-contained questions that a search engine over news articles can answer. "
    'Reply with only a JSON array of strings, for example ["question one?", "question two?"].'
)
WRITER_QUESTION = (
    "Write a short research brief on: {topic}. Cover the main facts from the sources, note any "
    "corrections between sources, and cite every sentence."
)
_CITE = re.compile(r"\[(\d+)\]")


async def _noop(stage: str, data: dict) -> None:
    """Default progress callback when nobody listens."""
    return


@dataclass
class Finding:
    """One sub-question and the /v1/ask response to it, plus the critic's verdict and notes."""
    question: str
    response: dict
    accepted: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def cited_articles(self) -> list[str]:
        """Ids of the articles the answer cited."""
        return [c["article_id"] for c in self.response.get("citations", [])]


class Planner:
    """Splits a research topic into sub-questions."""
    def __init__(self, router: ModelRouter, search: SearchFn):
        self.router, self.search = router, search

    async def plan(self, topic: str, n: int, filters: dict) -> tuple[list[str], str]:
        """Return the sub-questions and who made them (a model name or "heuristic"). Tries a model
        first and falls back to a plan built from search results.
        """
        try:
            res = await self.router.complete(PLANNER_SYSTEM.format(n=n), topic, route="big")
            questions = _parse_list(res.generation.text)[:n]
            if questions:
                return questions, res.generation.model
        except AllModelsFailed:
            pass
        # Heuristic: the topic itself, then one question per distinct top article.
        hits = await self.search(topic, 10, filters)
        # Only articles whose title shares a word with the topic: hybrid search always returns
        # something, and a sub-question about an unrelated article only adds noise.
        words = set(tokenize(topic))
        titles = list(dict.fromkeys(h["title"] for h in hits if words & set(tokenize(h["title"]))))
        questions = [topic] + [f'What does the article "{t}" report?' for t in titles]
        return questions[:n], "heuristic"


def _parse_list(text: str) -> list[str]:
    """Extract a JSON list of strings from model output, tolerating text around it. Returns [] if
    there is none.
    """
    m = re.search(r"\[.*\]", text or "", re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group())
    except json.JSONDecodeError:
        return []
    return [q.strip() for q in items if isinstance(q, str) and q.strip()]


class Critic:
    """Reviews findings with fixed rules (no model call)."""
    def review(self, findings: list[Finding]) -> list[str]:
        """Accept findings that produced a checked answer; reject the rest. Notes outdated sources
        and duplicate findings. Returns all notes.
        """
        notes: list[str] = []
        all_cited = {a for f in findings if f.response.get("mode") == "generated" for a in f.cited_articles}
        seen: list[frozenset] = []
        for f in findings:
            mode = f.response.get("mode")
            if mode != "generated":
                f.notes.append(f"rejected: mode {mode}")
                continue
            f.accepted = True
            for c in f.response.get("citations", []):
                for newer in c.get("superseded_by", []):
                    if newer in all_cited:
                        f.notes.append(f"{c['article_id']} is corrected by {newer}, which is also cited")
                    else:
                        f.notes.append(f"{c['article_id']} may be outdated: corrected by {newer}")
            key = frozenset(f.cited_articles)
            if key in seen:
                f.notes.append("duplicate: same sources as an earlier finding")
            seen.append(key)
            notes += [f"{f.question}: {n}" for n in f.notes]
        return notes


class Writer:
    """Writes the final brief from the accepted findings."""
    def __init__(self, router: ModelRouter):
        self.router = router

    async def write(self, topic: str, findings: list[Finding]) -> dict:
        """Write a cited brief with a model, keeping it only if it passes the same faithfulness gate
        as chat answers; otherwise list the findings with their citations renumbered.
        """
        sources, index = _global_sources(findings)
        if not sources:
            return {"summary": "No finding passed review, so there is no brief.", "writer": "none", "sources": []}
        try:
            res = await self.router.generate(WRITER_QUESTION.format(topic=topic), sources, "big")
            if check_answer(res.generation, sources).passed:
                return {"summary": res.generation.text, "writer": res.generation.model,
                        "sources": [_source_out(s) for s in sources]}
        except AllModelsFailed:
            pass
        lines = []
        for f in findings:
            if not f.accepted:
                continue
            # Each finding numbered its own sources from [1]; map them to the brief's global numbers.
            local = {c["n"]: index[c["chunk_id"]] for c in f.response.get("citations", [])}
            text = _CITE.sub(lambda m: f"[{local.get(int(m.group(1)), m.group(1))}]", f.response["answer"])
            lines.append(f"- {f.question} {text}")
        return {"summary": "\n".join(lines), "writer": "deterministic", "sources": [_source_out(s) for s in sources]}


def _global_sources(findings: list[Finding]) -> tuple[list[Source], dict[str, int]]:
    """Merge the sources cited by all accepted findings into one numbered list, without duplicates.
    Returns the list and a chunk id to number map.
    """
    sources: list[Source] = []
    index: dict[str, int] = {}
    for f in findings:
        if not f.accepted:
            continue
        cites = {c["chunk_id"]: c for c in f.response.get("citations", [])}
        for ctx in f.response.get("contexts", []):
            cid = ctx["chunk_id"]
            if cid in index or cid not in cites:
                continue
            c = cites[cid]
            index[cid] = len(sources) + 1
            sources.append(Source(index[cid], c["article_id"], cid, c["title"], c["source"], c["published_at"],
                                  ctx["text"], ctx.get("char_start", 0), c.get("superseded_by", [])))
    return sources, index


def _source_out(s: Source) -> dict:
    """A source as shown in the job result."""
    return {"n": s.n, "article_id": s.article_id, "chunk_id": s.chunk_id, "title": s.title, "source": s.source,
            "published_at": s.published_at, "superseded_by": s.superseded_by}


class ResearchWorkflow:
    """Runs the agents in a fixed order: planner, researchers (in parallel, capped by
    ``concurrency``), critic, writer.
    """
    def __init__(self, router: ModelRouter, ask: AskFn, search: SearchFn, concurrency: int = 2):
        self.planner, self.critic, self.writer = Planner(router, search), Critic(), Writer(router)
        self.ask = ask
        self.sem = asyncio.Semaphore(concurrency)

    async def run(self, topic: str, max_subquestions: int = 4, filters: dict | None = None,
                  progress: Progress = _noop) -> dict[str, Any]:
        """Research a topic end to end and return the brief, the findings and the critic's notes.
        ``progress`` is called after each stage.
        """
        filters = filters or {}
        questions, planner = await self.planner.plan(topic, max_subquestions, filters)
        await progress("planned", {"subquestions": questions, "planner": planner})

        async def research(q: str) -> Finding:
            async with self.sem:
                f = Finding(q, await self.ask(q, filters))
            await progress("researched", {"question": q, "mode": f.response.get("mode")})
            return f

        # All sub-questions start together; the semaphore lets only `concurrency` run at once,
        # so a long plan cannot flood the API or the model.
        findings = await asyncio.gather(*(research(q) for q in questions))
        notes = self.critic.review(findings)
        await progress("reviewed", {"accepted": sum(f.accepted for f in findings), "notes": len(notes)})
        brief = await self.writer.write(topic, findings)
        await progress("written", {"writer": brief["writer"]})
        return {
            "topic": topic,
            "planner": planner,
            "subquestions": questions,
            "findings": [{"question": f.question, "accepted": f.accepted, "notes": f.notes,
                          "mode": f.response.get("mode"), "answer": f.response.get("answer"),
                          "citations": f.response.get("citations", [])} for f in findings],
            "critic_notes": notes,
            **brief,
        }
