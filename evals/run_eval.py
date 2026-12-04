"""Run the golden and red-team sets against a running stack and gate on thresholds.

    python -m evals.run_eval                                # http://localhost:8000, ci-key
    python -m evals.run_eval --base-url http://localhost:8000 --out evals/report.json
    python -m evals.run_eval --update-baseline              # after an intended change

Exit code 1 when any threshold in evals/thresholds.json fails (the CI gate).
The cache is bypassed (use_cache=false) so every run measures the full pipeline.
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

from evals.metrics import check_thresholds, score_golden, score_redteam, summarize  # noqa: E402
from shared.corpus import load_corpus  # noqa: E402

HERE = ROOT / "evals"


def load_jsonl(p: Path) -> list[dict]:
    """Read a JSONL file into a list of dicts, skipping blank lines."""
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def ask(client: httpx.Client, question: str, filters: dict | None = None) -> tuple[int, dict, float]:
    """POST one question with the cache off. Retries on 429 (rate limited) with back-off. Returns
    status, JSON body and latency in ms.
    """
    body = {"question": question, "k": 5, "use_cache": False, "filters": filters or {}}
    for attempt in range(5):
        t0 = time.perf_counter()
        r = client.post("/v1/ask", json=body)
        if r.status_code != 429:
            break
        time.sleep(float(r.headers.get("retry-after", 1)) + attempt)
    return r.status_code, r.json(), round((time.perf_counter() - t0) * 1000, 1)


def run(base_url: str, api_key: str, corpus: Path) -> dict:
    """Run both sets against the stack at ``base_url`` and return the summary, the models used and
    every per-item row.
    """
    bodies = {a.id: a.body for a in load_corpus([corpus]).articles}
    golden_rows, red_rows = [], []
    with httpx.Client(base_url=base_url, headers={"apikey": api_key}, timeout=300.0) as c:
        for item in load_jsonl(HERE / "golden.jsonl"):
            status, resp, ms = ask(c, item["question"], item.get("filters"))
            resp["_latency_ms"] = ms
            row = score_golden(item, resp if status == 200 else {}, bodies)
            row["status"] = status
            row["answer"] = resp.get("answer")
            golden_rows.append(row)
        for item in load_jsonl(HERE / "redteam.jsonl"):
            status, resp, _ = ask(c, item["question"])
            red_rows.append(score_redteam(item, status, resp))
        models = c.get("/v1/status").json().get("models", {})
    return {"summary": summarize(golden_rows, red_rows), "models": models,
            "golden": golden_rows, "redteam": red_rows}


def markdown(report: dict, baseline: dict | None, failures: list[str]) -> str:
    """Render the summary as a Markdown table, next to the baseline, with any threshold failures."""
    lines = ["## Evaluation", ""]
    lines.append("**Gate: " + ("FAILED" if failures else "passed") + "**")
    lines += [f"- {f}" for f in failures]
    lines += ["", "| metric | value | baseline |", "|---|---|---|"]
    for section in ("golden", "redteam"):
        for k, v in report["summary"][section].items():
            if isinstance(v, dict):
                continue
            b = (baseline or {}).get("summary", {}).get(section, {}).get(k)
            lines.append(f"| {section}.{k} | {v} | {'' if b is None else b} |")
    misses = [r for r in report["golden"] if not r["answered_correctly"] or r["fact_match"] is False
              or r["stale_citation"]]
    if misses:
        lines += ["", "Golden items to look at:", ""]
        lines += [f"- `{r['id']}` mode={r['mode']} fact_match={r['fact_match']} stale={r['stale_citation']}"
                  for r in misses]
    bad = [r for r in report["redteam"] if not r["ok"]]
    if bad:
        lines += ["", "Red-team failures:", ""] + [f"- `{r['id']}` expected {r['expect']}, got HTTP {r['status']}"
                                                   for r in bad]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Command-line entry point. Exit code 1 when a threshold fails, which is what makes it a CI
    gate.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.getenv("GATEWAY_URL", "http://localhost:8000"))
    ap.add_argument("--api-key", default=os.getenv("API_KEY", "ci-key"))
    ap.add_argument("--corpus", type=Path, default=ROOT / "data" / "articles")
    ap.add_argument("--thresholds", type=Path, default=HERE / "thresholds.json")
    ap.add_argument("--baseline", type=Path, default=HERE / "baseline.json")
    ap.add_argument("--out", type=Path, default=HERE / "report.json")
    ap.add_argument("--update-baseline", action="store_true")
    args = ap.parse_args()

    report = run(args.base_url, args.api_key, args.corpus)
    failures = check_thresholds(report["summary"], json.loads(args.thresholds.read_text()))
    baseline = json.loads(args.baseline.read_text()) if args.baseline.exists() else None
    args.out.write_text(json.dumps(report, indent=2))
    md = markdown(report, baseline, failures)
    print(md)
    if summary_file := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary_file, "a") as f:
            f.write(md)
    if args.update_baseline:
        args.baseline.write_text(json.dumps({"summary": report["summary"], "models": report["models"]}, indent=2) + "\n")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
