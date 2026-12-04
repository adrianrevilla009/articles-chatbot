"""Submit a research job and poll it: python scripts/research.py "Northwind and Helio merger" """
import json
import os
import sys
import time
import urllib.request

BASE = os.getenv("GATEWAY_URL", "http://localhost:8000")
HEADERS = {"apikey": os.getenv("API_KEY", "demo-key"), "content-type": "application/json"}


def call(method: str, path: str, body: dict | None = None) -> dict:
    """Call the gateway with the API key and return the JSON response."""
    req = urllib.request.Request(BASE + path, method=method, headers=HEADERS,
                                 data=json.dumps(body).encode() if body else None)
    with urllib.request.urlopen(req) as r:
        return json.load(r)


job = call("POST", "/v1/research", {"topic": " ".join(sys.argv[1:]) or "Northwind and Helio merger"})
print("queued", job["job_id"])
seen = 0
while True:
    time.sleep(1)
    state = call("GET", job["status_url"])
    for step in state["steps"][seen:]:
        print(" ", step["stage"], {k: v for k, v in step.items() if k not in ("stage", "ts")})
    seen = len(state["steps"])
    if state["status"] in ("done", "failed"):
        break
if state["status"] == "failed":
    sys.exit(f"failed: {state['error']}")
result = state["result"]
print("\nBRIEF (" + result["writer"] + ")\n" + result["summary"] + "\n")
for s in result["sources"]:
    print(f"[{s['n']}] {s['title']} ({s['source']}, {s['published_at'][:10]})")
for note in result["critic_notes"]:
    print("critic:", note)
