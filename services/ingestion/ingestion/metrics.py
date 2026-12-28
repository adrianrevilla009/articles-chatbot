"""Prometheus metrics of the ingestion worker, served on METRICS_PORT (default 9100)."""
from prometheus_client import Counter, Histogram

MESSAGES = Counter("ingest_messages_total", "Articles received, by result", ["result"])
SUSPICIOUS = Counter("ingest_quarantined_documents_total", "Articles with chunks flagged as prompt injection")
SEARCHABLE_SECONDS = Histogram("ingest_searchable_seconds", "Delay from publishing a change to it being searchable",
                               buckets=(1, 2, 5, 10, 30, 60, 300, 900, 1800, 3600, 7200, 21600))

for _r in ("indexed", "invalid"):  # start at zero, so the first failure is already an increase
    MESSAGES.labels(_r)
