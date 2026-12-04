"""LLM-judged metrics with Ragas, run on demand (not in CI: it needs a judge model and costs tokens).

    pip install -r evals/requirements-ragas.txt
    python -m evals.ragas_eval --judge ollama:qwen2.5:7b          # free, local, slow
    python -m evals.ragas_eval --judge anthropic:claude-opus-5-5  # needs ANTHROPIC_API_KEY

For every golden question it asks the running stack (cache off, contexts on) and scores:
- faithfulness       (Ragas) share of answer claims supported by the retrieved contexts
- context_relevance  (Ragas) how relevant the retrieved contexts are to the question
and puts our own lexical faithfulness gate next to Ragas faithfulness, to see where the cheap
gate disagrees with an LLM judge. Results go to evals/ragas_report.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.run_eval import load_jsonl  # noqa: E402


def make_judge(spec: str):
    """Build the Ragas judge model from a spec: anthropic:<model> or ollama:<model> (via Ollama's
    OpenAI-compatible API).
    """
    from ragas.llms import llm_factory

    provider, _, model = spec.partition(":")
    if provider == "anthropic":
        import anthropic

        return llm_factory(model, provider="anthropic", client=anthropic.AsyncAnthropic())
    if provider == "ollama":
        from openai import AsyncOpenAI  # Ollama serves an OpenAI-compatible API under /v1

        base = os.getenv("OLLAMA_HOST_URL", "http://localhost:11434")
        return llm_factory(model, provider="openai", client=AsyncOpenAI(base_url=f"{base}/v1", api_key="ollama"))
    raise SystemExit(f"unknown judge {spec!r}; use anthropic:<model> or ollama:<model>")


async def main_async(args) -> None:
    """Ask every golden question, score each answer with Ragas, and write the report."""
    from ragas.metrics.collections import ContextRelevance, Faithfulness

    judge = make_judge(args.judge)
    faith, relevance = Faithfulness(llm=judge), ContextRelevance(llm=judge)
    rows = []
    async with httpx.AsyncClient(base_url=args.base_url, headers={"apikey": args.api_key}, timeout=300) as c:
        for item in load_jsonl(ROOT / "evals" / "golden.jsonl")[: args.limit]:
            r = await c.post("/v1/ask", json={"question": item["question"], "use_cache": False,
                                              "include_contexts": True, "filters": item.get("filters", {})})
            resp = r.json()
            contexts = [x["text"] for x in resp.get("contexts", [])]
            row = {"id": item["id"], "mode": resp.get("mode"),
                   "gate_faithfulness": (resp.get("postprocess") or {}).get("faithfulness")}
            if resp.get("mode") == "generated" and contexts:
                row["ragas_faithfulness"] = (await faith.ascore(
                    user_input=item["question"], response=resp["answer"], retrieved_contexts=contexts)).value
                row["ragas_context_relevance"] = (await relevance.ascore(
                    user_input=item["question"], retrieved_contexts=contexts)).value
            rows.append(row)
            print(json.dumps(row))

    def mean(key):
        xs = [r[key] for r in rows if r.get(key) is not None]
        return round(statistics.fmean(xs), 4) if xs else None

    disagreements = [r["id"] for r in rows if r.get("ragas_faithfulness") is not None
                     and r.get("gate_faithfulness") is not None
                     and (r["ragas_faithfulness"] >= 0.5) != (r["gate_faithfulness"] >= 0.8)]
    summary = {"judge": args.judge, "n": len(rows), "ragas_faithfulness": mean("ragas_faithfulness"),
               "ragas_context_relevance": mean("ragas_context_relevance"),
               "gate_faithfulness": mean("gate_faithfulness"), "gate_vs_ragas_disagreements": disagreements}
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="ollama:qwen2.5:7b")
    ap.add_argument("--base-url", default=os.getenv("GATEWAY_URL", "http://localhost:8000"))
    ap.add_argument("--api-key", default=os.getenv("API_KEY", "ci-key"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "evals" / "ragas_report.json"))
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
