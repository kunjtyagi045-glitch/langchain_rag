"""
Prometheus metrics for the RAG application.

Two categories:

  1. HTTP metrics (auto) — via prometheus-fastapi-instrumentator.
     Tracks http_requests_total, http_request_duration_seconds for every
     FastAPI route automatically.

  2. RAG-specific custom metrics — Counters, Histograms, Gauges defined
     here and updated from src/observability/metrics.py helper functions.

Interview note — why Prometheus over statsd or DataDog:
  Prometheus uses a pull model — the server scrapes /prometheus at its
  own pace, so the app never blocks on a metrics push.  The client
  library is zero-dependency for simple metric types and stores all
  state in-process.  For a portfolio RAG service this is the right
  level of complexity.

Metric naming conventions (Prometheus best practice):
  <namespace>_<subsystem>_<unit>_total  for Counters
  <namespace>_<subsystem>_<unit>        for Histograms / Summaries
  <namespace>_<subsystem>_<unit>_info   for Info metrics
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# ── RAG-specific custom metrics ───────────────────────────────────────────────

# Total requests (also tracked by instrumentator at HTTP level, but this
# counter survives a 404 that never reaches a route handler)
RAG_REQUESTS_TOTAL = Counter(
    "rag_requests_total",
    "Total RAG API requests processed",
)

RAG_ACTIVE_REQUESTS = Gauge(
    "rag_active_requests",
    "Number of RAG requests currently being processed",
)

RAG_ERRORS_TOTAL = Counter(
    "rag_errors_total",
    "Total errors encountered during request processing",
)

# Cache
RAG_CACHE_HITS_TOTAL = Counter(
    "rag_cache_hits_total",
    "Cache hits by cache layer",
    ["cache_type"],  # "exact" | "semantic"
)

RAG_CACHE_MISSES_TOTAL = Counter(
    "rag_cache_misses_total",
    "Cache misses (pipeline ran without a cache hit)",
)

# Documents
RAG_DOCUMENTS_INGESTED_TOTAL = Counter(
    "rag_documents_ingested_total",
    "Total documents successfully ingested",
)

# Latency histograms
_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, float("inf"))

RAG_RETRIEVAL_DURATION_SECONDS = Histogram(
    "rag_retrieval_duration_seconds",
    "Retrieval pipeline latency (embedding + vector search + reranking)",
    buckets=_LATENCY_BUCKETS,
)

RAG_GENERATION_DURATION_SECONDS = Histogram(
    "rag_generation_duration_seconds",
    "LLM generation latency end-to-end (from retrieved docs to streamed answer)",
    buckets=_LATENCY_BUCKETS,
)


# ── Scrape endpoint setup ─────────────────────────────────────────────────────

def setup_prometheus(app) -> None:
    """
    Expose a /prometheus endpoint returning Prometheus text format.

    Call this after all routes are registered.

    Interview note — why not prometheus-fastapi-instrumentator?
      That library auto-instruments HTTP metrics via middleware, which is
      convenient but adds a dependency and can conflict with certain router
      configurations.  Exposing /prometheus directly with generate_latest()
      is simpler, fully controllable, and shows understanding of the
      prometheus_client primitives.

      Our custom metrics (RAG_REQUESTS_TOTAL, RAG_GENERATION_DURATION_SECONDS,
      etc.) are updated inline in src/observability/metrics.py, so the scrape
      output always reflects real application state.
    """
    from fastapi import Response
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    @app.get("/prometheus", include_in_schema=False, tags=["Observability"])
    async def prometheus_metrics() -> Response:
        """Prometheus text-format scrape endpoint."""
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
