"""Prometheus metrics. Labels never contain user text."""

from prometheus_client import Counter, Histogram

REQUESTS = Counter("seniorcare_requests_total", "Answered chat requests", ["status", "language"])
REJECTED = Counter("seniorcare_rejected_total", "Requests rejected before processing", ["reason"])
LATENCY = Histogram(
    "seniorcare_answer_seconds",
    "End-to-end answer latency",
    buckets=(0.05, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120),
)
RETRIEVAL_LATENCY = Histogram(
    "seniorcare_retrieval_seconds",
    "Embedding plus index search latency",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
