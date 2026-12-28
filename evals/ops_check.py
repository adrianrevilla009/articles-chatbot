"""Check the operations metrics of a running stack against their limits, after some load.

    make observability && make loadtest && python -m evals.ops_check

Reads the recording rules of observability/rules/recording.yml from Prometheus, so CI, the dashboard
and the alerts use the same definitions. With ``--signals`` it also requires the user and data
metrics to be present: their values mean nothing under synthetic load, but a metric nobody can read
would be a silent gap. Exit code 1 when a limit fails or a metric is missing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent


def query(client: httpx.Client, expr: str) -> float | None:
    """Current value of an instant query, or None when there is no data (or NaN: no traffic)."""
    r = client.get("/api/v1/query", params={"query": expr})
    r.raise_for_status()
    result = r.json()["data"]["result"]
    value = float(result[0]["value"][1]) if result else math.nan
    return None if math.isnan(value) else value


def check(values: dict[str, float | None], limits: dict[str, dict]) -> list[str]:
    """Failed limits as readable lines. A rule without min or max only requires a value."""
    failures = []
    for name, rule in limits.items():
        value = values.get(name)
        if value is None:
            failures.append(f"{name}: not measured")
        elif "max" in rule and value > rule["max"]:
            failures.append(f"{name} = {value:.4g} > max {rule['max']}")
        elif "min" in rule and value < rule["min"]:
            failures.append(f"{name} = {value:.4g} < min {rule['min']}")
    return failures


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--prometheus", default=os.getenv("PROMETHEUS_URL", "http://localhost:9090"))
    ap.add_argument("--signals", action="store_true", help="also require the user and data metrics to be present")
    ap.add_argument("--wait", type=float, default=60, help="seconds to wait for Prometheus to have every metric")
    args = ap.parse_args()
    config = json.loads((HERE / "ops_thresholds.json").read_text())
    limits = config["limits"] | ({name: {} for name in config["signals"]} if args.signals else {})
    with httpx.Client(base_url=args.prometheus, timeout=10.0) as client:
        # Rules are evaluated every 10 s: give the last requests of the load test time to arrive.
        time.sleep(min(15, args.wait))
        deadline = time.time() + args.wait
        while True:
            values = {name: query(client, name) for name in limits}
            if None not in values.values() or time.time() > deadline:
                break
            time.sleep(5)
    failures = check(values, limits)
    lines = ["## Operations", "", "**Gate: " + ("FAILED" if failures else "passed") + "**",
             *[f"- {f}" for f in failures], "", "| metric | value | limit |", "|---|---|---|"]
    for name, rule in limits.items():
        limit = f"≤ {rule['max']}" if "max" in rule else f"≥ {rule['min']}" if "min" in rule else "present"
        lines.append(f"| {name} | {'' if values[name] is None else format(values[name], '.4g')} | {limit} |")
    print("\n".join(lines))
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(path, "a") as f:
            f.write("\n".join(lines) + "\n")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
