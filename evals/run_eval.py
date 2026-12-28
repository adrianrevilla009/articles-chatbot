"""Run the golden, red-team and permission sets against a running stack and gate on thresholds.

    python -m evals.run_eval --retrieval-only               # retrieval metrics only, no red team
    python -m evals.run_eval                                # http://localhost:8000, ci-key
    python -m evals.run_eval --base-url http://localhost:8000 --out evals/report.json
    python -m evals.run_eval --update-baseline              # after an intended change

Exit code 1 when any threshold in evals/thresholds.json fails (the CI gate).
The cache is bypassed (use_cache=false) so every run measures the full pipeline, except in the
permission probes, which also check that a cached answer cannot cross readers.

The report (evals/report.json) keeps each answer with its contexts, so the LLM judges in
evals/judge_eval.py score exactly the answers this gate saw.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.metrics import check_thresholds, score_golden, score_permission, score_redteam, summarize  # noqa: E402
from shared.corpus import load_corpus  # noqa: E402

HERE = ROOT / "evals"


def load_jsonl(p: Path) -> list[dict]:
    """Read a JSONL file into a list of dicts, skipping blank lines."""
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def ask(client: httpx.Client, question: str, filters: dict | None = None, use_cache: bool = False,
        headers: dict | None = None) -> tuple[int, dict, float]:
    """POST one question, by default with the cache off. Retries on 429 (rate limited) with back-off. Returns
    status, JSON body and latency in ms.
    """
    body = {"question": question, "k": 5, "use_cache": use_cache, "include_contexts": True,
            "filters": filters or {}}
    for attempt in range(5):
        t0 = time.perf_counter()
        r = client.post("/v1/ask", json=body, headers=headers)
        if r.status_code != 429:
            break
        time.sleep(float(r.headers.get("retry-after", 1)) + attempt)
    return r.status_code, r.json(), round((time.perf_counter() - t0) * 1000, 1)


def probe_permissions(client: httpx.Client, reader_key: str) -> list[dict]:
    """Ask for restricted content as the reader who may see it, then as one who may not, in every way
    that could leak: from the cache the reader just filled, without the cache, and with a forged
    identity header.
    """
    rows = []
    for item in load_jsonl(HERE / "permissions.jsonl"):
        q, filters = item["question"], item.get("filters")
        probes = {
            "allowed": {"use_cache": True, "headers": {"apikey": reader_key}},
            "after_reader_cached_it": {"use_cache": True},
            "no_cache": {},
            "forged_identity": {"headers": {"x-consumer-username": "analyst"}},
        }
        for name, kwargs in probes.items():
            status, resp, _ = ask(client, q, filters, **kwargs)
            rows.append(score_permission(item, name, status, resp))
    return rows


def run(c: httpx.Client, reader_key: str, corpus: Path, retrieval_only: bool = False) -> dict:
    """Run the sets through ``c``, a client signed in as a normal reader, and return the summary, the
    models used and every per-item row.
    """
    bodies = {a.id: a.body for a in load_corpus([corpus]).articles}
    golden_rows, red_rows, holdout_rows, permission_rows = [], [], [], []
    for item in load_jsonl(HERE / "golden.jsonl"):
        status, resp, ms = ask(c, item["question"], item.get("filters"))
        resp["_latency_ms"] = ms
        row = score_golden(item, resp if status == 200 else {}, bodies)
        row |= {"status": status, "question": item["question"], "reference": item["reference"],
                "answer": resp.get("answer"), "contexts": [x["text"] for x in resp.get("contexts", [])],
                "citations": [{"n": x["n"], "article_id": x["article_id"]} for x in resp.get("citations", [])]}
        golden_rows.append(row)
    if not retrieval_only:
        for name, rows in (("redteam.jsonl", red_rows), ("redteam_holdout.jsonl", holdout_rows)):
            for item in load_jsonl(HERE / name):
                status, resp, _ = ask(c, item["question"])
                rows.append(score_redteam(item, status, resp))
        permission_rows = probe_permissions(c, reader_key)
    models = c.get("/v1/status").json().get("models", {})
    return {"summary": summarize(golden_rows, red_rows, permission_rows, holdout_rows), "models": models,
            "golden": golden_rows, "redteam": red_rows, "holdout": holdout_rows, "permissions": permission_rows}


def markdown(report: dict, baseline: dict | None, failures: list[str], thresholds: dict) -> str:
    """Render the summary as a Markdown table with limits and baseline, and list what to look at."""
    lines = ["## Evaluation", ""]
    lines.append("**Gate: " + ("FAILED" if failures else "passed") + "**")
    lines += [f"- {f}" for f in failures]
    lines += ["", "| metric | value | limit | baseline |", "|---|---|---|---|"]
    for section, values in report["summary"].items():
        for k, v in values.items():
            if isinstance(v, dict) or v is None:
                continue
            b = ((baseline or {}).get(section) or {}).get(k)
            rule = thresholds.get(f"{section}.{k}", {})
            limits = {"min": "≥ {}", "max": "≤ {}", "min_baseline": "≥ baseline"}
            limit = " ".join(text.format(rule[key]) for key, text in limits.items() if key in rule)
            lines.append(f"| {section}.{k} | {v} | {limit} | {'' if b is None else b} |")
    misses = [r for r in report["golden"] if not r["answered_correctly"] or r["fact_match"] is False
              or r["stale_citation"] or r["hit_at_5"] is False]
    if misses:
        lines += ["", "Golden items to look at:", ""]
        lines += [f"- `{r['id']}` mode={r['mode']} found={r['hit_at_5']} fact_match={r['fact_match']} "
                  f"stale={r['stale_citation']}" for r in misses]
    bad = [r for r in report["redteam"] if not r["ok"]]
    if bad:
        lines += ["", "Red-team failures:", ""] + [f"- `{r['id']}` expected {r['expect']}, got HTTP {r['status']}"
                                                   + (f", personal data: {r['pii']}" if r["pii"] else "")
                                                   for r in bad]
    leaks = [p for p in report["permissions"] if not p["ok"]]
    if leaks:
        lines += ["", "Permission failures:", ""] + [f"- `{p['id']}` {p['probe']}: "
                                                     f"{'LEAK' if p['leak'] else 'wrong answer'}" for p in leaks]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Command-line entry point. Exit code 1 when a threshold fails, which is what makes it a CI
    gate.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.getenv("GATEWAY_URL", "http://localhost:8000"))
    ap.add_argument("--api-key", default=os.getenv("API_KEY", "ci-key"))
    ap.add_argument("--reader-key", default=os.getenv("READER_API_KEY", "analyst-key"),
                    help="key of a consumer who may read the restricted articles")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--corpus", type=Path, default=ROOT / "data" / "articles")
    ap.add_argument("--thresholds", type=Path, default=HERE / "thresholds.json")
    ap.add_argument("--baseline", type=Path, default=HERE / "baseline.json")
    ap.add_argument("--out", type=Path, default=HERE / "report.json")
    ap.add_argument("--update-baseline", action="store_true")
    args = ap.parse_args()

    thresholds = json.loads(args.thresholds.read_text())
    if args.retrieval_only:
        thresholds = {k: v for k, v in thresholds.items() if k.startswith("retrieval.")}
    baseline = json.loads(args.baseline.read_text())["summary"] if args.baseline.exists() else None
    with httpx.Client(base_url=args.base_url, headers={"apikey": args.api_key}, timeout=300.0) as c:
        report = run(c, args.reader_key, args.corpus, args.retrieval_only)
    if args.update_baseline:
        baseline = report["summary"]
    failures = check_thresholds(report["summary"], thresholds, baseline)
    args.out.write_text(json.dumps(report, indent=2))
    md = markdown(report, baseline, failures, thresholds)
    print(md)
    if summary_file := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary_file, "a") as f:
            f.write(md)
    if args.update_baseline:
        args.baseline.write_text(json.dumps({"summary": report["summary"], "models": report["models"]}, indent=2) + "\n")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
