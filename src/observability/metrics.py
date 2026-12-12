"""
In-process application metrics.

Maintains two parallel representations:
  1. AppMetrics dataclass — simple in-memory counters for the /metrics JSON
     endpoint (readable by humans and the frontend health check).
  2. Prometheus metrics — imported lazily from src.observability.prometheus
     and updated in every mutation helper so /prometheus always reflects
     current state.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

_start_time: float = time.monotonic()
_lock = threading.Lock()


# ── Prometheus bridge (lazy import avoids circular import at module load) ─────

def _prom():
    """Return the prometheus module, or None if unavailable."""
    try:
        import src.observability.prometheus as p
        return p
    except Exception:
        return None


@dataclass
class AppMetrics:
    requests_total: int = 0
    requests_active: int = 0
    errors_total: int = 0
    documents_ingested: int = 0
    cache_hits_exact: int = 0
    cache_hits_semantic: int = 0
    cache_misses: int = 0

    # Latency accumulators (seconds); compute mean externally
    retrieval_latency_sum: float = 0.0
    retrieval_latency_count: int = 0
    generation_latency_sum: float = 0.0
    generation_latency_count: int = 0

    @property
    def uptime_seconds(self) -> float:
        return time.monotonic() - _start_time

    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits_exact + self.cache_hits_semantic + self.cache_misses
        if total == 0:
            return 0.0
        return (self.cache_hits_exact + self.cache_hits_semantic) / total

    @property
    def avg_retrieval_latency_ms(self) -> float:
        if self.retrieval_latency_count == 0:
            return 0.0
        return (self.retrieval_latency_sum / self.retrieval_latency_count) * 1000

    @property
    def avg_generation_latency_ms(self) -> float:
        if self.generation_latency_count == 0:
            return 0.0
        return (self.generation_latency_sum / self.generation_latency_count) * 1000


_metrics = AppMetrics()


def get_metrics() -> AppMetrics:
    return _metrics


# ── Mutation helpers (all thread-safe via lock) ───────────────────────────────

def inc_requests() -> None:
    with _lock:
        _metrics.requests_total += 1
        _metrics.requests_active += 1
    if p := _prom():
        p.RAG_REQUESTS_TOTAL.inc()
        p.RAG_ACTIVE_REQUESTS.inc()


def dec_active() -> None:
    with _lock:
        _metrics.requests_active = max(0, _metrics.requests_active - 1)
    if p := _prom():
        p.RAG_ACTIVE_REQUESTS.dec()


def inc_errors() -> None:
    with _lock:
        _metrics.errors_total += 1
    if p := _prom():
        p.RAG_ERRORS_TOTAL.inc()


def inc_documents() -> None:
    with _lock:
        _metrics.documents_ingested += 1
    if p := _prom():
        p.RAG_DOCUMENTS_INGESTED_TOTAL.inc()


def record_cache_hit(semantic: bool = False) -> None:
    cache_type = "semantic" if semantic else "exact"
    with _lock:
        if semantic:
            _metrics.cache_hits_semantic += 1
        else:
            _metrics.cache_hits_exact += 1
    if p := _prom():
        p.RAG_CACHE_HITS_TOTAL.labels(cache_type=cache_type).inc()


def record_cache_miss() -> None:
    with _lock:
        _metrics.cache_misses += 1
    if p := _prom():
        p.RAG_CACHE_MISSES_TOTAL.inc()


def record_retrieval_latency(seconds: float) -> None:
    with _lock:
        _metrics.retrieval_latency_sum += seconds
        _metrics.retrieval_latency_count += 1
    if p := _prom():
        p.RAG_RETRIEVAL_DURATION_SECONDS.observe(seconds)


def record_generation_latency(seconds: float) -> None:
    with _lock:
        _metrics.generation_latency_sum += seconds
        _metrics.generation_latency_count += 1
    if p := _prom():
        p.RAG_GENERATION_DURATION_SECONDS.observe(seconds)
