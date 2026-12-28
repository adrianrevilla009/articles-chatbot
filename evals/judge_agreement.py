"""Does the LLM judge agree with people? A manual check with a spreadsheet.

    python -m evals.judge_agreement export                 # judge_report.json -> judge_labels.csv
    # open evals/judge_labels.csv, read each answer, fill the `human` column with pass or fail
    python -m evals.judge_agreement score                  # agreement, exit 1 below 85%

The export hides the judge's verdict in the last column only; label before you look at it. Rows are
picked so that the judge's fails come first: a sample of passes alone would hide disagreement.
Label at least 30 rows. Repeat after changing the judge model, its prompts or the metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIN_AGREEMENT = 0.85
MIN_LABELS = 30
METRICS = ("faithfulness", "correctness", "completeness", "citation_support")
FIELDS = ["id", "metric", "question", "answer", "reference", "contexts", "human", "judge"]
_WORDS = {"pass": True, "1": True, "yes": True, "y": True, "fail": False, "0": False, "no": False, "n": False}


def export(report: dict, limits: dict[str, float], n: int) -> list[dict]:
    """Rows to label: judge fails first, then passes, alternating over metrics within each group."""
    rows = []
    for r in report["rows"]:
        for m in METRICS:
            if (score := r["scores"].get(m)) is not None:
                rows.append({"id": r["id"], "metric": m, "question": r["question"], "answer": r["answer"],
                             "reference": r["reference"], "contexts": "\n---\n".join(r["contexts"]), "human": "",
                             "judge": "pass" if score >= limits[m] else "fail"})
    fails = [r for r in rows if r["judge"] == "fail"]
    passes = [r for r in rows if r["judge"] == "pass"]
    fails = fails[: max(n // 2, n - len(passes))]
    step = max(1, len(passes) // max(1, n - len(fails)))
    return (fails + passes[::step])[:n]


def agreement(rows: list[dict]) -> dict:
    """Share of equal verdicts, and Cohen's kappa, which discounts agreement by chance."""
    pairs = []
    for r in rows:
        human = (r.get("human") or "").strip().lower()
        if human:
            if human not in _WORDS:
                raise SystemExit(f"{r['id']}/{r['metric']}: human must be pass or fail, got {human!r}")
            pairs.append((_WORDS[human], _WORDS[r["judge"].strip().lower()]))
    n = len(pairs)
    if not n:
        return {"n": 0, "agreement": None, "kappa": None}
    same = sum(h == j for h, j in pairs) / n
    ph, pj = sum(h for h, _ in pairs) / n, sum(j for _, j in pairs) / n
    chance = ph * pj + (1 - ph) * (1 - pj)
    return {"n": n, "agreement": round(same, 4), "kappa": round((same - chance) / (1 - chance), 4) if chance < 1 else None,
            "judge_too_lenient": sum(j and not h for h, j in pairs), "judge_too_strict": sum(h and not j for h, j in pairs)}


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["export", "score"])
    ap.add_argument("--report", type=Path, default=HERE / "judge_report.json")
    ap.add_argument("--labels", type=Path, default=HERE / "judge_labels.csv")
    ap.add_argument("-n", type=int, default=40)
    args = ap.parse_args()
    if args.command == "export":
        if args.labels.exists():
            sys.exit(f"{args.labels} exists; move it first so finished labels are not overwritten")
        rows = export(json.loads(args.report.read_text()), json.loads((HERE / "judge_thresholds.json").read_text()), args.n)
        with args.labels.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows to {args.labels}")
        return
    with args.labels.open(newline="", encoding="utf-8") as f:
        result = agreement(list(csv.DictReader(f)))
    print(json.dumps(result, indent=2))
    if result["n"] < MIN_LABELS:
        sys.exit(f"only {result['n']} labels; label at least {MIN_LABELS}")
    sys.exit(0 if result["agreement"] >= MIN_AGREEMENT else 1)


if __name__ == "__main__":
    main()
